"""Reproduce both wafer metrology experiments from versioned CSV inputs."""

import argparse
import json
from pathlib import Path

import pandas as pd

from . import process, spatial
from .data import DATA, development, read_data
from .evaluation import summary


def save(frame, path):
    frame.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")


def audit_log(predictions, labels, features, matches):
    """Compare the worst B1 log to its actual training split, without dropping it."""
    case = predictions[predictions.model == "B1"].nlargest(1, "abs_error").iloc[0]
    train = labels.loc[(labels.lot <= 7) & (labels.lot != case.lot), "experiment_key"]
    joined = features.merge(matches, on="experiment_key", validate="one_to_one")
    joined["other_fraction"] = joined.n_other / joined.n_rows
    names = ["n_rows", "duration_s", "other_fraction"]
    names += [col for col in features if col.startswith("all__")]
    frame = joined.set_index("experiment_key")[names]
    sample = frame.loc[case.experiment_key]
    history = frame.loc[train]
    return pd.DataFrame({
        "experiment_key": case.experiment_key, "feature": names,
        "value": sample, "train_min": history.min(), "train_max": history.max(),
        "outside": (sample < history.min()) | (sample > history.max()),
    }).reset_index(drop=True)


def run(directory=DATA, out=Path("results"), holdout=False, render=True):
    wafer, signals = read_data(directory)
    dev_w, dev_s = development(wafer, signals)
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    targets = pd.DataFrame(spatial.TARGETS, columns=["x_mm", "y_mm"])
    save(targets, out / "targets.csv")

    if render:
        from . import plots
        plots.sampling(out)
        plots.stages(dev_s, out)

    # Scope even the diagnostic and feature tables to development by default.
    for test in ([False, True] if holdout else [False]):
        survey, logs = (wafer, signals) if test else (dev_w, dev_s)
        tag = "test" if test else "dev"
        labels, features, matches = process.prepare(survey, logs)
        for name, frame in [("labels", labels), ("features", features), ("matches", matches)]:
            save(frame, out / (f"{name}.csv" if test else f"{name}_dev.csv"))
        a = spatial.evaluate(survey, test)
        b = process.evaluate(labels, features, test)
        probes = spatial.probe_sensitivity(survey, test)
        channels = process.channel_ablation(labels, features, test)
        save(probes, out / f"A_probes_{tag}.csv")
        save(channels, out / f"B_channels_{tag}.csv")
        save(a, out / f"A_{tag}.csv")
        save(b, out / f"B_{tag}.csv")
        scores = pd.concat([a[b.columns], b], ignore_index=True)
        pooled = summary(scores)
        save(pooled, out / f"metrics_{tag}.csv")
        save(summary(scores, by_lot=True), out / f"by_lot_{tag}.csv")
        save(process.missing_sensitivity(labels, b), out / f"B_sensitivity_{tag}.csv")
        save(audit_log(b, labels, features, matches), out / f"B_failure_{tag}.csv")
        worst = spatial.worst_case(survey, a)
        (out / f"A_failure_{tag}.json").write_text(
            json.dumps(worst, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"\n{tag} | absolute and RMS errors in micrometres")
        print(pooled.to_string(index=False, float_format="{:.6f}".format))
        if render:
            plots.maps(a, worst, out / f"A_maps_{tag}.png")
            plots.scatter(b, out / f"B_scatter_{tag}.png")
            if test:
                from .explorer import build_explorer
                plots.paired(a, b, out / "paired.png")
                build_explorer(survey, a, b, out / "index.html",
                               probes=probes, channels=channels)
    print(f"\nOutputs: {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA, help="Directory with the two benchmark files")
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--holdout", action="store_true", help="Also evaluate fixed lots 8-10 and build HTML")
    parser.add_argument("--tables-only", action="store_true", help="Skip plots and HTML")
    args = parser.parse_args()
    run(args.data, args.out, args.holdout, not args.tables_only)
