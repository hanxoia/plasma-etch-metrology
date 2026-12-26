"""Fit on lots 1–7, then predict new wafers from sparse readings or process logs."""

import argparse
from pathlib import Path

import pandas as pd

from . import data, process, spatial


def _example(wafer, signals, key, model):
    held = wafer.loc[wafer.lot_number.between(8, 10) & wafer.experiment_key.eq(key)]
    if held.empty:
        raise ValueError(f"Expected a wafer from lots 8–10, e.g. 2024-08-22_04. Got {key!r}.")
    if model in spatial.MODELS:
        sites, _ = spatial.MODELS[model]
        xy = pd.MultiIndex.from_frame(held[["X", "Y"]] / 1000)
        return held.loc[xy.isin(sites), ["experiment_key", "X", "Y", "stepheight"]]
    return signals.loc[signals.experiment_key.eq(key)]


def _input_file(path, model):
    if not path.name.lower().endswith((".csv", ".csv.gz")):
        raise ValueError("Expected a .csv or .csv.gz input")
    frame = pd.read_csv(path, dtype={"experiment_key": str})
    if model in spatial.MODELS:
        required = ["experiment_key", "X", "Y", "stepheight"]
    else:
        required = ["experiment_key", "time_s", *process.SENSORS]
        if "phase" in frame:
            required.append("phase")
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing input columns for {model}: {sorted(missing)}")
    return frame[required]


def run(model: str, source: Path | None, key: str | None, out: Path) -> None:
    """Apply the chosen model and create a new predictions file exclusively."""
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Refusing to overwrite {out}. Choose a new --out path.")
    if out.suffix.lower() != ".csv":
        raise ValueError("--out must end in .csv")

    wafer, signals = data.read_data()
    train, logs = data.development(wafer, signals)
    query = _input_file(source, model) if source else _example(wafer, signals, key, model)
    if model in spatial.MODELS:
        result = spatial.predict(train, query, model)
        result.insert(1, "model", model)
    else:
        labels, features, _ = process.prepare(train, logs)
        result = process.predict_new(labels, features, query, model)

    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", encoding="utf-8", newline="") as stream:
        result.to_csv(stream, index=False)
    print(f"{model}: {len(result)} predictions in micrometres saved to {out}")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog=(
            "A requires experiment_key, X, Y and stepheight in micrometres "
            "(9 sites for A0/A1, 5 for A2/A3). B requires experiment_key, "
            f"time_s and {', '.join(process.SENSORS)}. The phase column is optional."
        ),
    )
    parser.add_argument("model", choices=[*spatial.MODELS, *process.MODELS])
    query = parser.add_mutually_exclusive_group(required=True)
    query.add_argument("--input", type=Path, help="New readings or logs (.csv or .csv.gz)")
    query.add_argument("--wafer", help="Replay a held-out wafer, e.g. 2024-08-22_04")
    parser.add_argument("--out", type=Path, required=True, help="New output CSV file")
    args = parser.parse_args(argv)
    try:
        run(args.model, args.input, args.wafer, args.out)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
