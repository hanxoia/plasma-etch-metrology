"""Chronological virtual metrology. Never train on a delayed or future label."""

import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .process import KEY, SENSORS, mark_phase, prepare


def cycle_pairs(states):
    """Pair adjacent etch and pass runs in the active subsequence."""
    active = np.flatnonzero(states != "other")
    sequence = states[active]
    runs = np.split(active, np.flatnonzero(sequence[1:] != sequence[:-1]) + 1)
    return [(a, b) for a, b in zip(runs, runs[1:]) if states[a[0]] == "etch"]


def process_table(wafer, signals):
    """Summarize within-wafer variation, retaining paired-cycle order."""
    labels, features, matches = prepare(wafer, signals)
    if matches.status.eq("label_only").any():
        raise ValueError("Missing process log for a labeled wafer")
    # This archive uses one distinct processing date per lot. Schedule all logs
    # before revealing labels, including rows with no metrology result.
    dates = features[KEY].str.split("_").str[0]
    schedule = {d: i+1 for i, d in enumerate(sorted(dates.unique()))}
    lots = dates.map(schedule)
    checked = labels[KEY].str.split("_").str[0].map(schedule)
    if len(schedule) != 10 or not checked.eq(labels.lot).all():
        raise ValueError("Expected the verified one-date-per-lot archive")
    summaries = []
    for key, block in signals.groupby(KEY):
        pairs = cycle_pairs(mark_phase(block))
        if len(pairs) < 2:
            raise ValueError(f"Need two complete proxy cycles in {key}")
        readings = block[list(SENSORS)].to_numpy()
        # One row per proxy cycle. Equal cycle weights regardless of dwell.
        contrast = np.stack([readings[a].mean(0) - readings[b].mean(0) for a, b in pairs])
        t = np.linspace(-1, 1, len(contrast))
        slope = t @ contrast / (t @ t)
        row = {KEY: key, "cycles": len(contrast)}
        for i, name in enumerate(SENSORS):
            row["slope_" + name] = slope[i]
            row["spread_" + name] = contrast[:, i].std()
        summaries.append(row)
    return (features.assign(lot=lots).merge(labels[[KEY, "depth_um"]], how="left",
                                           on=KEY, validate="1:1")
            .merge(pd.DataFrame(summaries), on=KEY, validate="1:1").sort_values(KEY))


def forecast(table, lot, delay=0):
    """Replay one lot. Review the largest feature shifts in a completed batch."""
    if delay not in (0, 1) or lot not in range(4, 11):
        raise ValueError("Require lot 4..10 and delay 0 or 1")
    last = lot - 1 - delay
    hist = table[table.lot <= last].dropna(subset=["depth_um"])
    query = table[table.lot == lot].sort_values(KEY)
    if query.empty or set(hist.lot) != set(range(1, last + 1)):
        raise ValueError("Incomplete lot history")
    active = [s for s in table if s.startswith("active__")]
    drift = active + [s for s in table if s.startswith("drift__")]
    cycle = active + [s for s in table if s.startswith(("slope_", "spread_"))]
    specs = {"B2": (active, Ridge()), "B4": (drift, Ridge()),
             "Cycle": (cycle, Ridge()), "PLS": (cycle, PLSRegression(n_components=3, scale=False)),
             "Trees": (cycle, ExtraTreesRegressor(n_estimators=64, min_samples_leaf=3,
                                                   random_state=17, n_jobs=1)),
             "Recent": (drift, Ridge())}
    rows = []
    for name, (cols, model) in specs.items():
        train = hist[hist.lot > last - 3] if name == "Recent" else hist
        pipe = make_pipeline(StandardScaler(), model).fit(train[cols], train.depth_um)
        pred = pipe.predict(query[cols]).ravel()
        shift = abs(pipe[0].transform(query[cols])).max(axis=1)
        review = np.zeros(len(query), dtype=bool)
        review[np.argsort(-shift, kind="stable")[:len(query) // 5]] = True
        rows.append(query[[KEY, "lot", "cycles"]].assign(
            model=name, delay=delay, train_start=train.lot.min(), train_end=last,
            predict_um=pred, shift=shift, review=review,
            error=abs(pred - query.depth_um)))
    return pd.concat(rows, ignore_index=True)


def rolling(table):
    return pd.concat([forecast(table, k, delay) for k in range(4, 11)
                      for delay in (0, 1)], ignore_index=True)
