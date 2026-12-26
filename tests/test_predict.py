"""Compare public CLI predictions with the fixed holdout experiment."""

import numpy as np
import pandas as pd
import pytest

from src import data, predict, process, spatial

KEY = "2024-08-22_04"


@pytest.fixture(scope="module")
def tables():
    return data.read_data()


@pytest.fixture(scope="module")
def expected(tables):
    wafer, signals = tables
    labels, features, _ = process.prepare(wafer, signals)
    a = spatial.evaluate(wafer, holdout=True)
    b = process.evaluate(labels, features, holdout=True)
    return pd.concat([a[a.experiment_key == KEY], b[b.experiment_key == KEY]])


@pytest.mark.parametrize("model", [*spatial.MODELS, *process.MODELS])
def test_replay_matches_holdout(model, tables, expected, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "read_data", lambda: tables)
    out = tmp_path / "nested" / "pred.csv"
    predict.main([model, "--wafer", KEY, "--out", str(out)])
    result = pd.read_csv(out)
    truth = expected.loc[expected.model == model]
    assert set(result.experiment_key) == {KEY}
    assert set(result.model) == {model}
    assert len(result) == (80 if model.startswith("A") else 1)
    assert "true" not in result
    np.testing.assert_allclose(result.pred, truth.pred, atol=1e-9)
    if model.startswith("A"):
        np.testing.assert_array_equal(result[["x_mm", "y_mm"]], truth[["x_mm", "y_mm"]])


@pytest.mark.parametrize("model", ["A1", "B2"])
def test_external_csv(model, tables, expected, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "read_data", lambda: tables)
    wafer, signals = tables
    if model == "A1":
        one = wafer[wafer.experiment_key == KEY]
        xy = pd.MultiIndex.from_frame(one[["X", "Y"]] / 1000)
        query = one.loc[xy.isin(spatial.NINE), ["experiment_key", "X", "Y", "stepheight"]]
    else:
        query = signals.loc[signals.experiment_key == KEY].drop(columns="phase")
    source = tmp_path / ("one.csv" if model == "A1" else "one.csv.gz")
    query.assign(experiment_key="new_wafer").to_csv(source, index=False)
    out = tmp_path / "pred.csv"
    predict.main([model, "--input", str(source), "--out", str(out)])
    result = pd.read_csv(out)
    assert set(result.experiment_key) == {"new_wafer"}
    np.testing.assert_allclose(result.pred, expected.loc[expected.model == model, "pred"])


def test_refuse_overwrite(tmp_path):
    existing = tmp_path / "data.csv"
    existing.write_bytes(b"preserve this")
    with pytest.raises(SystemExit, match="2"):
        predict.main(["A1", "--input", str(existing), "--out", str(existing)])
    assert existing.read_bytes() == b"preserve this"


@pytest.mark.parametrize("args", [
    [],
    ["--wafer", KEY, "--input", "another.csv"],
    ["--wafer", "2024-07-02_01"],
    ["--wafer", "unknown"],
])
def test_reject_invalid_sources(args, tables, monkeypatch, tmp_path):
    monkeypatch.setattr(data, "read_data", lambda: tables)
    out = tmp_path / "pred.csv"
    with pytest.raises(SystemExit, match="2"):
        predict.main(["A1", *args, "--out", str(out)])
    assert not out.exists()
