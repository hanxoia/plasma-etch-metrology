"""Common-panel reconstruction and chronological process benchmarks."""

import pandas as pd

from .data import read_data
from .design import reconstruction
from .forward import process_table, rolling
from .spatial import GRID


def tables():
    wafer, logs = read_data()
    a = reconstruction(wafer)
    scheduled = rolling(process_table(wafer, logs))
    b = scheduled.dropna(subset=["error"]).copy()
    grouping = ["layout", "model", "budget"]
    a["edge"] = a.errors.where(a.radius >= 80)
    designs = a.groupby(grouping, as_index=False).agg(
        cal_flags=("cal_flags", "first"), test_flags=("test_flags", "first"),
        sites=("sites", "first"), n_sites=("target", "nunique"),
        mae=("errors", "mean"), p95=("errors", lambda v: v.quantile(.95)),
        edge_mae=("edge", "mean"), coverage=("covered", "mean"), width=("width", "mean"))
    designs["family"] = designs.layout.str.replace(r"\d+$", "", regex=True)
    summary = designs.groupby(["model", "budget", "family"], as_index=False)[
        ["mae", "p95", "edge_mae", "coverage", "width"]].mean()
    a_lot = a.groupby(grouping + ["lot"], as_index=False).agg(
        mae=("errors", "mean"), covered=("covered", "mean"))
    fields = ["delay", "model"]
    b_lot = b.groupby(fields + ["lot"], as_index=False).agg(
        mae=("error", "mean"), max_error=("error", "max"), count=("error", "size"))
    b["kept_error"] = b.error.where(~b.review)
    metrics = b.groupby(fields, as_index=False).agg(
        mae=("error", "mean"), p95=("error", lambda v: v.quantile(.95)),
        kept_mae=("kept_error", "mean"), scored_reviews=("review", "sum"))
    worst = b_lot.groupby(fields, as_index=False).agg(worst_lot=("mae", "max"))
    metrics = metrics.merge(worst, on=fields, validate="1:1")
    coords = pd.DataFrame(GRID, columns=["x_mm", "y_mm"]).rename_axis("site").reset_index()
    coords["scored"] = coords.site.isin(a.target.unique())
    decisions = []
    for (delay, model), block in scheduled.groupby(fields):
        for tolerance in (0.1, 0.2, 0.3):
            known = block.error.notna()
            outside = block.error > tolerance
            decisions.append(dict(delay=delay, model=model, tolerance=tolerance,
                                  n=len(block), sent=int(block.review.sum()),
                                  scored=int(known.sum()),
                                  unknown_sent=int((block.review & ~known).sum()),
                                  caught=int((outside & block.review).sum()),
                                  missed=int((outside & ~block.review).sum()),
                                  extra=int((known & ~outside & block.review).sum())))
    return dict(review=pd.DataFrame(decisions), layouts=designs, spatial=summary, spatial_lots=a_lot, coordinates=coords,
                schedule=scheduled, rolling=b, process=metrics, process_lots=b_lot)


if __name__ == "__main__":
    from .export import run
    run(tables)
