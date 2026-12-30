import numpy as np
import pandas as pd
import pytest
from src.transfer import paired, load


def test_archive_pairs_by_actual_position_and_rejects_duplicates():
    dense, early, logs = load()
    p = paired(dense, early.sample(frac=1, random_state=10), logs)
    assert p['x'].shape == (73, 9)
    assert p['target'].shape == (73, 80)
    assert sum(p['lot'] >= 4) == 44
    with pytest.raises(ValueError):
        paired(dense, pd.concat([early, early.iloc[:1]]), logs)


def test_real_predictions_do_not_see_either_future_label():
    from src.transfer import predict
    rng = np.random.default_rng(1)
    p = {name: rng.normal(size=(40, size)) for name, size in
         [('x', 9), ('proxy', 9), ('target', 80), ('process', 24)]}
    p.update(lot=np.repeat([1, 2, 3, 4], 10), early=rng.normal(size=40), later=rng.normal(size=40))
    ref = predict(p, 4, 1)
    for key in ('early', 'later', 'target', 'proxy'):
        p[key][20:] += 100
    again = predict(p, 4, 1)
    for name in ref:
        if name != "A_simulated":
            np.testing.assert_allclose(again[name], ref[name])
    p["x"][30:] += 100
    for name, values in predict(p, 4, 1).items():
        if name.startswith("B_"):
            np.testing.assert_allclose(values, ref[name])


def test_estimates_are_paired_by_wafer_and_scored_by_lot():
    from src.transfer import tables
    records = pd.DataFrame(tables()["wafer"])
    assert len(records) == 44 * 10 * 2
    assert records.groupby(["method", "delay"]).lot.nunique().eq(5).all()
    assert (records.train_end < records.lot - records.delay).all()


def test_independent_result_check_does_not_accept_broken_scores(tmp_path):
    from src.export import verify_table
    p = tmp_path / "reference.csv"
    q = tmp_path / "computed.csv"
    p.write_text("case,mae\nforward,0.10000\n")
    q.write_text("case,mae\nforward,0.1000000001\n")
    verify_table(p, q)
    for bad in ["case,mae\nforward,0.25\n", "case,mae\nreverse,0.1\n", "case,mae\n"]:
        q.write_text(bad)
        with np.testing.assert_raises(ValueError):
            verify_table(p, q)


def test_cross_table_depth_column_uses_two_different_subtractions():
    from src.transfer import label_audit
    dense, early, _ = load()
    audit = label_audit(dense, early)
    assert audit[0]["consumed_max"] < 1e-7 and audit[0]["remaining_max"] > .1
    assert audit[1]["remaining_max"] < 1e-7 and audit[1]["consumed_max"] > .1


def test_posthoc_checks_hold_early_target_fixed_for_consumed_formula():
    from src.transfer import tables
    result = tables()
    matched = result["harmonized"].query("formula == 'consumed' and method == 'B_direct'")
    primary = result["summary"].query("method == 'B_direct'")
    np.testing.assert_allclose(matched.mae, primary.mae, atol=1e-8)
