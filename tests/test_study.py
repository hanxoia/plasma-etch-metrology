import numpy as np
import pandas as pd
import pytest

from src.design import choose_sites


def test_one_sensor_chooses_predictive_location_not_noisy_distractor():
    # Site 1 perfectly tracks the target, 0 is unrelated, 2 constant.
    samples = np.array([[1, 4, 1, 4], [-1, 4, 1, 4],
                        [1, -4, 1, -4], [-1, -4, 1, -4]], dtype=float)
    assert choose_sites(samples, [0, 1, 2], [3], 1) == [1]
    with pytest.raises(ValueError):
        choose_sites(samples, [0, 1], [1, 3], 1)


def test_new_wafer_truth_cannot_change_layout_bands_or_estimates():
    from src.design import reconstruction
    from src.data import read_data
    from src.spatial import GRID
    survey, _ = read_data()
    baseline = reconstruction(survey, random_starts=1)
    # (19, 0) is a scoring point, never a candidate.
    mask = (survey.lot_number == 8) & (survey.X == 19000) & (survey.Y == 0)
    survey.loc[mask, 'stepheight'] += 20
    changed = reconstruction(survey, random_starts=1)
    assert len(GRID) == 89 and mask.any()
    assert baseline.errors.mean() < changed.errors.mean()
    pd.testing.assert_frame_equal(baseline[['sites', 'width', 'estimate']],
                                  changed[['sites', 'width', 'estimate']])
    assert baseline.groupby(['layout', 'model', 'budget']).size().nunique() == 1
    assert set(baseline.budget) == {5, 9, 13}


def test_pair_phase_runs_ignoring_idle_and_partial_ends():
    from src.forward import cycle_pairs
    states = ['pass', 'etch', 'etch', 'other', 'pass', 'pass',
              'etch', 'pass', 'other', 'etch']
    pairs = cycle_pairs(np.asarray(states))
    assert [(a.tolist(), b.tolist()) for a, b in pairs] == [([1, 2], [4, 5]), ([6], [7])]


def test_unreturned_labels_cannot_change_rolling_predictions_or_review():
    from src.forward import process_table, forecast
    from src.data import read_data
    table = process_table(*read_data())
    assert table.cycles.min() > 1
    first = forecast(table, 8, delay=1)
    table.loc[table.lot >= 7, "depth_um"] += 100
    again = forecast(table, 8, delay=1)
    cols = ["model", "predict_um", "review", "train_end"]
    pd.testing.assert_frame_equal(first[cols], again[cols])
    assert (first.train_end == 6).all()
    assert first.groupby("model").review.sum().eq(2).all()
    with pytest.raises(ValueError):
        forecast(table, 8, delay=-1)


def test_rolling_report_matches_manual_reference_and_counts_wafers():
    from src.study import tables
    out = tables()
    rows = out['rolling']
    b2 = rows[(rows.delay == 0) & (rows.model == "B2")]
    assert len(b2) == 59
    assert b2.error.mean() == pytest.approx(0.158684, abs=1e-6)
    assert out['layouts'].n_sites.nunique() == 1


def test_offline_export_matches_the_numeric_record(tmp_path):
    import csv
    from src.export import publish
    publish({"sample": [{"trial": 4, "value": 0.125}]}, tmp_path)
    with (tmp_path / "sample.csv").open() as f:
        assert list(csv.DictReader(f)) == [{"trial": "4", "value": "0.125"}]
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    assert '"value":0.125' in html and "@@TABLES@@" not in html


def test_guard_replaces_only_extreme_input_and_keeps_wafer_level():
    from src.design import guard_inputs
    train = np.array([[8., 10., 13.], [10., 12., 15.], [12., 14., 17.]])
    before = np.array([[11., 13., 100.], [9., 11., 14.]])
    fixed, flags = guard_inputs(train, before)
    np.testing.assert_allclose(fixed, [[11., 13., 16.], [9., 11., 14.]])
    assert flags.sum() == 1 and before[0, 2] == 100.


def test_entire_batch_competes_for_review_even_without_measurements():
    from src.forward import forecast, process_table
    from src.data import read_data
    wafer, logs = read_data()
    table = process_table(wafer, logs)
    full = forecast(table, 10)
    depth = full[full.model == "B4"]
    assert len(depth) == 10 and depth.review.sum() == 2
    assert depth.error.isna().sum() == 6
    table.loc[table.lot == 10, "depth_um"] = 100.
    again = forecast(table, 10)
    assert full.review.equals(again.review)
    with pytest.raises(ValueError):
        process_table(wafer, logs[logs.experiment_key != wafer.experiment_key.iloc[0]])
