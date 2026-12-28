"""Exercise the release pipeline with isolated outputs and the bundled inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import read_data
from src.run import run


def test_input_integrity(tmp_path):
    (tmp_path / "wafer.csv").write_text("incomplete data", encoding="utf8")
    with pytest.raises(ValueError, match="wafer.csv"):
        read_data(tmp_path)


def test_default_scope(tmp_path):
    run(out=tmp_path, render=False)
    assert not list(tmp_path.glob("*_test.*"))
    assert not (tmp_path / "index.html").exists()
    assert pd.read_csv(tmp_path / "labels_dev.csv").lot.max() == 7
    assert len(pd.read_csv(tmp_path / "features_dev.csv")) == 65


def test_reproduce_release(tmp_path):
    run(out=tmp_path, holdout=True)
    published = Path(__file__).resolve().parents[1] / "docs" / "results"
    for name in ("metrics_dev", "metrics_test", "by_lot_dev", "by_lot_test",
                 "B_sensitivity_test", "A_test", "B_test", "A_probes_test",
                 "B_channels_dev", "B_channels_test", "A_probes_dev"):
        output = pd.read_csv(tmp_path / f"{name}.csv")
        reference = pd.read_csv(published / f"{name}.csv")
        pd.testing.assert_frame_equal(output, reference, rtol=1e-7, atol=1e-8)
    for task, unit_count, models in [("A", 80, 7), ("B", 1, 6)]:
        table = pd.read_csv(tmp_path / f"{task}_test.csv")
        assert len(table) == models * 23 * unit_count
        np.testing.assert_allclose(table.abs_error, (table.true - table.pred).abs(), atol=1e-8)
    html = (tmp_path / "index.html").read_text(encoding="utf8")
    assert "__HOLDOUT_DATA__" not in html
    assert "2024-08-22_04" in html and "2024-08-07_08" in html
    assert "<script src=" not in html
    assert "A5" in html and "B4" in html and "PlatenRFLoadPower" in html
    assert (tmp_path / "paired.png").is_file()
    assert len(list(tmp_path.glob("*.png"))) == 7
    audit = pd.read_csv(tmp_path / "B_failure_test.csv")
    assert audit.loc[audit.feature.str.startswith("all__"), "outside"].sum() == 10
