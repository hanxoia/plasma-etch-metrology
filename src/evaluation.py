"""Fixed lot splits and pooled errors shared by both experiments."""

import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut


def splits(lots, holdout=False):
    """Yield indices into the original wafer array, even for interleaved lots."""
    groups = np.asarray(lots)
    if groups.ndim != 1 or not np.isin(groups, np.arange(1, 11)).all():
        raise ValueError("Expected a vector of lot numbers in 1..10")
    dev = np.flatnonzero(groups <= 7)
    if np.unique(groups[dev]).size != 7:
        raise ValueError("All seven development lots are required")
    if holdout:
        test = np.flatnonzero(groups >= 8)
        if np.unique(groups[test]).size != 3:
            raise ValueError("Holdout requires lots 8, 9 and 10")
        yield dev, test
    else:
        for train, val in LeaveOneGroupOut().split(dev, groups=groups[dev]):
            yield dev[train], dev[val]


def metrics(frame):
    """All errors are in micrometres. A row is a site in A or a wafer in B."""
    y, yhat = (frame[c].to_numpy(dtype=float) for c in ["true", "pred"])
    errors = np.abs(yhat - y)
    if not len(errors) or not np.isfinite(errors).all():
        raise ValueError("Cannot score empty or non-finite predictions")
    return {
        "wafers": frame.experiment_key.nunique(),
        "n": len(frame),
        "mae": errors.mean(),
        "rmse": np.sqrt(np.mean(errors**2)),
        "p95": np.quantile(errors, 0.95),
        "max": errors.max(),
    }


def summary(scores, by_lot=False):
    rows = []
    for name, group in scores.groupby("model", sort=True):
        if by_lot:
            for lot, sub in group.groupby("lot", sort=True):
                rows.append({"model": name, "lot": lot, **metrics(sub)})
        else:
            rows.append({"model": name, **metrics(group)})
    return pd.DataFrame(rows)
