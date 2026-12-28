"""End-to-end checks for the additional metrology methods."""

import numpy as np
import pandas as pd
import pytest

from src import data, spatial, process


def test_bounded_effect_of_a_single_corrupt_training_target():
    # All training wafers are identical except one bad point, on one wafer.
    survey = pd.read_csv(data.DATA / "wafer.csv")
    train = survey.loc[survey.lot_number == 1].copy()
    train["stepheight"] = 40.0
    train.loc[train.index[0], "stepheight"] = 4.0
    xy = pd.MultiIndex.from_frame(train[["X", "Y"]] / 1000)
    sparse = train[xy.isin(spatial.NINE)].iloc[:9].assign(experiment_key="unseen")
    assert abs(spatial.predict(train, sparse, "A1").pred.min() - 40) > 1
    np.testing.assert_allclose(spatial.predict(train, sparse, "A5").pred, 40, atol=1e-4)


def test_active_drift_uses_chronological_samples_not_elapsed_wall_time():
    log = pd.DataFrame({
        "experiment_key": ["x"] * 6,
        "time_s": [0, .2, .4, .6, .8, 42],
        "SourceRFLoadPower": [2000, 2000, 0, 2000, 2000, 2000],
        "Gas4Flow": [0, 200, 0, 0, 200, 0],
        "Gas5Flow": [400, 0, 0, 400, 0, 400],
        "PlatenRFLoadPower": 10, "PlatenDcBias": 4,
        "Pressure": [1, 1, 999, 1, 5, 9],
    })
    features, _ = process.extract_features(log)
    # First three active samples are constant at 1. Final pair has mean 7, std 2.
    assert features.at[0, "drift__Pressure__mean"] == pytest.approx(6)
    assert features.at[0, "drift__Pressure__std"] == pytest.approx(2)


def test_probe_shift_only_changes_one_of_nine_inputs():
    # The template averages all inputs, so a 0.09 µm shift moves each target by 0.01.
    wafer = pd.read_csv(data.DATA / "wafer.csv")
    cases = spatial.probe_sensitivity(wafer, holdout=True, models=("A0",), shift=.09)
    assert len(cases) == 9
    assert set(zip(cases.x_mm, cases.y_mm)) == set(spatial.NINE)
    assert set(cases.n) == {2 * 23 * 80}
    np.testing.assert_allclose(cases.max_change, .01, atol=1e-10)


def test_omitted_sensor_cannot_affect_conditional_ablation():
    folder = data.DATA.parent / "docs" / "results"
    labels = pd.read_csv(folder / "labels_dev.csv")
    features = pd.read_csv(folder / "features_dev.csv")
    original = process.channel_ablation(labels, features)
    features["active__Pressure__mean"] = 0
    features["drift__Pressure__std"] = 0
    modified = process.channel_ablation(labels, features)
    assert set(original.omitted) == {*process.SENSORS, "none"}
    # The relative delta can change because the full model still uses pressure.
    for col in ("mae", "p95", "max", "rmse"):
        np.testing.assert_allclose(original.loc[original.omitted == "Pressure", col],
                                   modified.loc[modified.omitted == "Pressure", col])
    assert not np.allclose(original.mae, modified.mae)
