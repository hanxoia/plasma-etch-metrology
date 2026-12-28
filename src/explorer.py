"""Pack the fixed-lot evaluation into a self-contained offline explorer."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import process, spatial


def _pack(wafer: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """Align by wafer and site, including when prediction tables are shuffled."""
    measured = wafer.loc[wafer.lot_number.isin([8, 9, 10])].copy()
    measured["x_mm"] = measured.X / 1000
    measured["y_mm"] = measured.Y / 1000
    sites = ["x_mm", "y_mm"]
    key = "experiment_key"
    keys = sorted(measured[key].unique())
    if len(keys) != 23 or not measured[key].str.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}").all():
        raise ValueError("The explorer expects 23 holdout wafers from lots 8–10")

    # Shared targets first, then the 5 axial inputs, then the 4 diagonal inputs.
    axial = [(0, 0), (-76, 0), (76, 0), (0, -76), (0, 76)]
    inputs = axial + [(x, y) for x in (-57, 57) for y in (-57, 57)]
    grid = set(zip(measured.x_mm, measured.y_mm))
    targets = sorted(grid.difference(inputs), key=lambda pair: pair[::-1])
    if len(grid) != 89 or len(targets) != 80:
        raise ValueError("Unexpected coordinates for the 89 measured sites")

    a_keys = [key, "model", *sites]
    b_keys = [key, "model"]
    a_long = a.set_index(a_keys, verify_integrity=True)
    b_long = b.set_index(b_keys, verify_integrity=True)
    if len(a_long) != len(keys) * len(spatial.MODELS) * 80 or len(b_long) != len(keys) * len(process.MODELS):
        raise ValueError("The explorer requires all methods for each task")

    def checked_pred(rows: pd.DataFrame, truth: np.ndarray, lot: int) -> list:
        if not rows.lot.eq(lot).all() or not np.allclose(rows.true, truth, rtol=0, atol=1e-7):
            raise ValueError(f"Predictions do not match the measured data for lot {lot}")
        return rows.pred.astype(float).tolist()

    records = []
    for name, group in measured.groupby(key, sort=True):
        ordered = group.set_index(sites, verify_integrity=True).loc[targets + inputs]
        lot = int(ordered.lot_number.iloc[0])
        if not ordered.lot_number.eq(lot).all():
            raise ValueError(f"Multiple lot numbers for {name}")
        height = ordered.stepheight.to_numpy(dtype=float)
        depth = float(ordered.si_etch.mean())
        record = {"id": str(name), "lot": lot, "height": height.tolist(), "depth": depth}
        for model in spatial.MODELS:
            aa = a_long.loc[[(name, model, x, y) for x, y in targets]]
            record[model] = checked_pred(aa, height[:80], lot)
        for model in process.MODELS:
            bb = b_long.loc[[(name, model)]]
            record[model] = checked_pred(bb, np.array([depth]), lot)[0]
        records.append(record)
    return {"sites": targets + inputs, "wafers": records}


def build_explorer(wafer: pd.DataFrame, a: pd.DataFrame, b: pd.DataFrame, out: Path,
                   *, probes: pd.DataFrame, channels: pd.DataFrame) -> None:
    """Render one UTF-8 HTML file with inline SVG, styles, scripts and holdout data."""
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    report = _pack(wafer, a, b)
    report["probes"] = probes.to_dict("records")
    report["channels"] = channels[channels.omitted != "none"].to_dict("records")
    payload = json.dumps(report, separators=(",", ":"), allow_nan=False)
    html = template.replace("__HOLDOUT_DATA__", payload.replace("<", r"\u003c"))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(html.encode("utf-8"))
