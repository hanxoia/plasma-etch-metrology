"""Verify frozen inputs and load only matched training lots when requested."""

import gzip
import hashlib
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
HASHES = {
    "wafer.csv": "95def8cab01f5046cdce9b6186614431e716a644fc0bd33d6e098d3768c62ad4",
    "signals.csv.gz": "3cc180f2840b3ed2f3c91328ee214725e1de9b40403d443641d6ba11e881f093",
}


def read_data(directory=DATA):
    """Verify the *uncompressed* CSVs, independent of the gzip library version."""
    directory = Path(directory)
    for name, expected in HASHES.items():
        opener = gzip.open if name.endswith(".gz") else open
        with opener(directory / name, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"{name} differs from the frozen Zenodo v1 benchmark")
    return pd.read_csv(directory / "wafer.csv"), pd.read_csv(directory / "signals.csv.gz")


def development(wafer, signals):
    survey = wafer[wafer.lot_number <= 7]
    logs = signals[signals.experiment_key.isin(survey.experiment_key)]
    return survey, logs
