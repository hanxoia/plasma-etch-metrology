"""Regression and leakage checks for sparse wafer reconstruction."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import spatial


@pytest.fixture(scope="module")
def wafer():
    return pd.read_csv(Path(__file__).parents[1] / "data" / "wafer.csv")


def _sample(frame, sites):
    index = pd.MultiIndex.from_frame(frame[["X", "Y"]] / 1000)
    return frame.loc[index.isin(sites), ["experiment_key", "X", "Y", "stepheight"]]


def test_design_and_coordinate_order(wafer):
    assert len(spatial.GRID) == 89
    assert spatial.NINE[:5] == spatial.FIVE
    assert len(spatial.TARGETS) == 80
    assert set(spatial.TARGETS).isdisjoint(spatial.NINE)
    assert spatial.TARGETS == tuple(sorted(spatial.TARGETS, key=lambda p: (p[1], p[0])))
    full = spatial._heights(wafer.sample(frac=1, random_state=37), spatial.GRID)
    assert full.shape == (88, 89)
    assert full.at["2024-07-02_01", (0, 0)] == pytest.approx(42.7074)


def test_template_shifts_all_targets_by_one(wafer):
    train = wafer.iloc[:89].copy()
    held = _sample(train, spatial.NINE).copy()
    held["experiment_key"] = "synthetic"
    held["stepheight"] += 1
    result = spatial.predict(train, held, "A0")
    truth = _sample(train, spatial.TARGETS).sort_values(["Y", "X"])
    np.testing.assert_allclose(result.pred, truth.stepheight + 1)


@pytest.mark.parametrize("model", list(spatial.MODELS))
def test_sparse_inference_is_keyed(wafer, model):
    train = wafer[wafer.lot_number <= 7]
    sites, _ = spatial.MODELS[model]
    sparse = _sample(wafer[wafer.lot_number == 8], sites)
    pred = spatial.predict(train, sparse, model)
    assert pred.shape == (800, 4)
    pd.testing.assert_frame_equal(
        pred, spatial.predict(train.iloc[::-1], sparse.iloc[::-1], model)
    )
    with pytest.raises(ValueError, match="disjoint"):
        spatial.predict(wafer, sparse, model)
    with pytest.raises(ValueError, match="fixed sites"):
        spatial.predict(train, sparse.iloc[1:], model)
    with pytest.raises(ValueError, match="fixed sites"):
        spatial.predict(train, wafer[wafer.lot_number == 8], model)


def test_reject_bad_survey(wafer):
    with pytest.raises(ValueError, match="Duplicate"):
        spatial.evaluate(pd.concat([wafer, wafer.iloc[:1]]))
    with pytest.raises(ValueError, match="finite"):
        spatial.evaluate(wafer.assign(stepheight=np.inf))
    with pytest.raises(ValueError, match="fixed sites"):
        spatial.evaluate(wafer.assign(X=wafer.X / 1000))
    with pytest.raises(ValueError, match="one lot"):
        broken = wafer.copy()
        broken.loc[0, "lot_number"] = 2
        spatial.evaluate(broken)


@pytest.mark.parametrize(
    "holdout,n,mae,worst,n_train",
    [
        (False, 65, [0.104984, 0.064194, 0.069475, 0.103344, 0.053575, 0.039094, 0.060395], "2024-08-01_07", 55),
        (True, 23, [0.085076, 0.051241, 0.054418, 0.083538, 0.045640, 0.035269, 0.047567], "2024-08-22_04", 65),
    ],
)
def test_frozen_protocol(wafer, holdout, n, mae, worst, n_train):
    scores = spatial.evaluate(wafer, holdout)
    assert len(scores) == 7 * 80 * n
    assert scores.experiment_key.nunique() == n
    assert set(scores.lot) == (set(range(8, 11)) if holdout else set(range(1, 8)))
    assert not scores.duplicated(["model", "experiment_key", "x_mm", "y_mm"]).any()
    assert scores.groupby(["experiment_key", "x_mm", "y_mm"]).size().eq(7).all()
    np.testing.assert_allclose(scores.groupby("model").abs_error.mean(), mae, atol=1e-6)
    case = spatial.worst_case(wafer, scores)
    assert case["experiment_key"] == worst
    assert case["training_site"]["n"] == n_train
    assert all(p["stepheight"] > 0 for p in case["neighbors"])


def test_test_labels_cannot_affect_predictions(wafer):
    original = spatial.evaluate(wafer, holdout=True)
    changed = wafer[["experiment_key", "lot_number", "X", "Y", "stepheight"]].copy()
    targets = _sample(changed[changed.lot_number >= 8], spatial.TARGETS)
    changed.loc[targets.index, "stepheight"] += 10
    replay = spatial.evaluate(changed, holdout=True)
    np.testing.assert_allclose(replay.pred, original.pred)
    np.testing.assert_allclose(replay.true, original.true + 10)
