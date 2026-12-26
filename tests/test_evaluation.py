import numpy as np
import pandas as pd
import pytest

from src.evaluation import metrics, splits


def test_interleaved_splits_are_disjoint_and_exhaustive():
    lots = np.array([8, 3, 5, 1, 10, 2, 3, 4, 9, 6, 7])
    valid = []
    for train, val in splits(lots):
        assert set(lots[train]).isdisjoint(lots[val])
        assert set(lots[train]) | set(lots[val]) == set(range(1, 8))
        valid.extend(val)
    assert sorted(valid) == list(np.flatnonzero(lots <= 7))
    (train, test), = splits(lots, True)
    assert set(train) == set(valid)
    assert set(lots[test]) == {8, 9, 10}


@pytest.mark.parametrize("lots", [[1, 2, 3], [0, 1], [1, np.nan], [[1]]])
def test_invalid_lots(lots):
    with pytest.raises(ValueError):
        list(splits(lots))


def test_pooled_error():
    pred = pd.DataFrame(dict(experiment_key=["a", "a", "b"], true=[1, 1, 1], pred=[4, -3, 1]))
    assert metrics(pred) == pytest.approx(
        dict(wafers=2, n=3, mae=7/3, rmse=np.sqrt(25/3), p95=3.9, max=4)
    )
    pred.loc[0, "pred"] = np.nan
    with pytest.raises(ValueError):
        metrics(pred)
