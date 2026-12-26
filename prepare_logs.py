"""Rebuild the compact input files from Zenodo 17122442 v1 (CC BY 4.0)."""

import argparse
import csv
import gzip
import hashlib
import io
import re
from pathlib import Path
from urllib.request import urlopen

import h5py
import numpy as np
import pandas as pd

from src.process import SENSORS, mark_phase

MEASUREMENTS = "Si_Oxide_etch_89_points.csv"
MD5 = {
    MEASUREMENTS: "446e75b040eea37b634eeb8f763a62fc",
    "Process_data.nc": "4567d24ec2125102a2e5129203ba31fa",
    "Dictionary_process.nc": "0dde5a3a913eb1fa8512ef2f8748fb34",
}


def source(folder, name, allow_download):
    """Compare each file to the checksum published by the data authors."""
    path = folder / name
    if path.exists():
        content = path.read_bytes()
    elif allow_download:
        with urlopen(f"https://zenodo.org/records/17122442/files/{name}?download=1",
                     timeout=120) as response:
            content = response.read()
    else:
        raise FileNotFoundError(f"Missing {path}. Use --download or supply the v1 file.")
    if hashlib.md5(content, usedforsecurity=False).hexdigest() != MD5[name]:
        raise ValueError(f"Zenodo v1 checksum mismatch for {name}")
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path


def decode(group, dictionary):
    """Decode the six named columns even when channel order/count changes."""
    names = group["feature"].asstr()[:].tolist()
    indices = [names.index("Stat3_Etch_MV_" + channel) for channel in SENSORS]
    codes = group["data"][:][:, indices]
    if codes.min() < 0 or codes.max() >= len(dictionary):
        raise ValueError(f"Invalid code in {group.name}")
    values = dictionary[codes].astype(float)
    time = group["times"][:].astype(float)
    seconds = np.round(time - time[0], 3)
    if (len(seconds) != len(values) or not np.isfinite(seconds).all()
            or not np.isfinite(values).all() or (np.diff(seconds) <= 0).any()):
        raise ValueError(f"Invalid readings or timestamps in {group.name}")
    phase = mark_phase(pd.DataFrame(values, columns=SENSORS))
    return zip(seconds.tolist(), phase.tolist(), values.tolist())


def rebuild(raw_dir, out, download=False):
    files = [source(raw_dir, name, download) for name in MD5]
    survey, process, lookup = files
    out.mkdir(exist_ok=True, parents=True)
    count = 0
    with h5py.File(lookup) as table:
        dictionary = table["data"][:]
    with (
        h5py.File(process) as logs,
        io.BytesIO() as buffer,
    ):
        with (
            gzip.GzipFile(filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=6) as gz,
            io.TextIOWrapper(gz, encoding="utf-8", newline="") as stream,
        ):
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["experiment_key", "time_s", "phase", *SENSORS])
            for name in sorted(logs):
                match = re.fullmatch(r"Day_(\d{4}_\d{2}_\d{2})_Wafer_(\d{2})", name)
                if not match:
                    raise ValueError(f"Unexpected wafer name {name}")
                key = match[1].replace("_", "-") + "_" + match[2]
                for time, phase, row in decode(logs[name], dictionary):
                    writer.writerow([key, time, phase, *row])
                    count += 1
        if len(logs) != 96 or count != 313169:
            raise ValueError("Unexpected log coverage")
        (out / "signals.csv.gz").write_bytes(buffer.getvalue())
    (out / "wafer.csv").write_bytes(survey.read_bytes())
    print(f"Rebuilt {count:,} samples for 96 logs in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("raw"))
    parser.add_argument("--out", type=Path, default=Path("build/data"))
    parser.add_argument("--download", action="store_true", help="Fetch missing source files")
    args = parser.parse_args()
    rebuild(args.raw_dir, args.out, args.download)
