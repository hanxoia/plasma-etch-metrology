"""Sensor, target, pairing and leakage checks using the bundled public data."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import process

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def wafer():
    return pd.read_csv(DATA / "wafer.csv")


@pytest.fixture(scope="module")
def signals():
    return pd.read_csv(DATA / "signals.csv.gz")


@pytest.fixture(scope="module")
def tables(wafer, signals):
    return process.prepare(wafer, signals)


def test_strict_phase_boundaries():
    readings = pd.DataFrame({
        "SourceRFLoadPower": [1001, 1001, 1000, 1001, 1001, 1001],
        "Gas4Flow": [100, 160, 100, 150, 151, 151],
        "Gas5Flow": [301, 299, 301, 301, 300, 301],
    })
    assert process.mark_phase(readings).tolist() == [
        "etch", "pass", "other", "other", "other", "other",
    ]


def test_sensor_and_time_checks(signals):
    log = signals.iloc[:3245].copy()
    bad = log.copy()
    bad.loc[0, "phase"] = "pass"
    with pytest.raises(ValueError, match="phase"):
        process.extract_features(bad)
    bad = log.copy()
    bad.loc[1, "time_s"] = 0
    with pytest.raises(ValueError, match="time_s"):
        process.extract_features(bad)
    with pytest.raises(ValueError, match="Nonfinite"):
        process.extract_features(log.assign(Pressure=np.inf))
    with pytest.raises(ValueError, match="passivation"):
        process.extract_features(log[log.phase != "pass"])


def test_label_integrity(wafer):
    first = wafer.iloc[:89]
    with pytest.raises(ValueError, match="Duplicate"):
        process.make_labels(pd.concat([first, first.iloc[:1]]))
    with pytest.raises(ValueError, match="89"):
        process.make_labels(first.iloc[:-1])
    with pytest.raises(ValueError, match="one lot"):
        process.make_labels(first.assign(lot_number=np.arange(89)))


def test_public_input_contract(tables):
    labels, features, audit = tables
    assert labels.shape[0] == 88
    assert labels.missing.sum() == 157
    assert labels.missing.gt(0).sum() == 20
    assert labels.iloc[0].depth_um == pytest.approx(44.288991, abs=1e-6)
    assert features.shape == (96, 61)
    assert np.isfinite(features[process.FEATURES]).all().all()
    assert audit.status.value_counts().to_dict() == {"matched": 88, "log_only": 8}
    assert audit.gaps_gt_0p3s.gt(0).sum() == 69
    assert audit.max_dt_s.max() == pytest.approx(45.2)
    assert audit[["n_etch", "n_pass", "n_other"]].sum().tolist() == [205797, 62099, 45273]
    assert audit.n_rows.sum() == 313169


def test_hand_computed_pressure(signals, tables):
    _, features, _ = tables
    first = features.iloc[0]
    log = signals[signals.experiment_key == first.experiment_key]
    active = log.loc[log.phase != "other", "Pressure"].to_numpy()
    assert first.active__Pressure__mean == pytest.approx(active.mean(), abs=1e-12)
    assert first.active__Pressure__std == pytest.approx(active.std(ddof=0), abs=1e-12)


def test_feature_whitelist_and_keys(tables):
    labels, features, _ = tables
    for extra in ("depth_um", "active__si_etch__mean"):
        with pytest.raises(ValueError, match="60 sensor"):
            process.evaluate(labels, features.assign(**{extra: 1}))
    with pytest.raises(pd.errors.MergeError):
        process.evaluate(labels, pd.concat([features, features.iloc[:1]]))
    with pytest.raises(ValueError, match="Missing process log"):
        process.evaluate(labels, features.iloc[1:])


def test_dev_is_keyed_and_independent_of_test_labels(tables):
    labels, features, _ = tables
    dev = process.evaluate(labels, features)
    assert dev.groupby("model").size().tolist() == [65] * 6
    assert set(dev.lot) == set(range(1, 8))
    assert not dev.duplicated(["model", "experiment_key"]).any()
    altered = labels.copy()
    altered.loc[labels.lot > 7, "depth_um"] += 100
    recomputed = process.evaluate(altered.sample(frac=1, random_state=9),
                                  features.sample(frac=1, random_state=10))
    pd.testing.assert_frame_equal(dev, recomputed)
    for lot, fold in dev[dev.model == "B0"].groupby("lot"):
        train = labels[(labels.lot != lot) & (labels.lot <= 7)]
        np.testing.assert_allclose(fold.pred, train.depth_um.mean())


def test_holdout_and_missing_site_diagnostic(tables):
    labels, features, _ = tables
    test = process.evaluate(labels, features, holdout=True)
    assert test.groupby("model").size().tolist() == [23] * 6
    assert set(test.lot) == {8, 9, 10}
    assert not test.duplicated(["model", "experiment_key"]).any()
    np.testing.assert_allclose(
        test.groupby("model").abs_error.mean(),
        [0.298414, 0.693416, 0.147626, 0.171918, 0.132567, 0.265594], atol=1e-6,
    )
    sensitivity = process.missing_sensitivity(labels, test)
    assert sensitivity.loc[sensitivity.group == "interpolated", "n"].eq(2).all()
    complete = sensitivity[sensitivity.group == "complete"]
    np.testing.assert_allclose(complete.mae_um, complete.observed_mae_um)


def test_inference_uses_only_logs_and_training_labels(tables, signals):
    labels, features, _ = tables
    keys = labels.loc[labels.lot == 8, "experiment_key"].iloc[:2]
    new = signals[signals.experiment_key.isin(keys)].drop(columns="phase")
    eligible = labels[labels.lot <= 7]
    preds = process.predict_new(eligible, features, new)
    test = process.evaluate(labels, features, holdout=True)
    expected = test[(test.model == "B2") & test.experiment_key.isin(keys)]
    np.testing.assert_allclose(preds.pred, expected.pred)
    with pytest.raises(ValueError, match="training wafer"):
        process.predict_new(eligible, features, signals.iloc[:3245])
