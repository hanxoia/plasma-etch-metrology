"""Wafer-level virtual metrology using completed equipment logs only."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .evaluation import metrics, splits

KEY = "experiment_key"
SENSORS = (
    "Gas4Flow", "Gas5Flow", "Pressure", "SourceRFLoadPower",
    "PlatenRFLoadPower", "PlatenDcBias",
)
SEGMENTS = ("all", "active", "etch", "pass", "drift")
FEATURES = [
    f"{segment}__{sensor}__{stat}"
    for segment in SEGMENTS
    for sensor in SENSORS
    for stat in ("mean", "std")
]
MODELS = {
    "B0": (), "B1": ("all",), "B2": ("active",), "B3": ("etch", "pass"),
    "B4": ("active", "drift"), "B5": ("drift",),
}


def _check_table(frame, numeric):
    """Reject silent key loss from groupby and missing values from aggregations."""
    if frame.empty or not frame.columns.is_unique:
        raise ValueError("Expected a nonempty table with unique columns")
    missing = set([KEY, *numeric]).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame[KEY].isna().any() or frame[KEY].eq("").any():
        raise ValueError("Missing experiment_key")
    if not all(pd.api.types.is_numeric_dtype(frame[col]) for col in numeric):
        raise ValueError("Expected numeric measurements, sensor readings and time")
    if not np.isfinite(frame[numeric].to_numpy(dtype=float, na_value=np.nan)).all():
        raise ValueError("Nonfinite measurement, sensor or time")


def make_labels(wafer: pd.DataFrame) -> pd.DataFrame:
    """Average 89 silicon depths per wafer, retaining an observed-site diagnostic."""
    _check_table(wafer, ["lot_number", "X", "Y", "si_etch"])
    if "postox_thickness_nan" not in wafer or not pd.api.types.is_numeric_dtype(
        wafer["postox_thickness_nan"]
    ):
        raise ValueError("Need numeric postox_thickness_nan for the missing-site audit")
    if not np.isfinite(wafer["postox_thickness_nan"].dropna()).all():
        raise ValueError("Invalid oxide measurement")
    if wafer.duplicated([KEY, "X", "Y"]).any():
        raise ValueError("Duplicate measurement site within a wafer")
    groups = wafer.groupby(KEY)
    if not groups.size().eq(89).all() or len(wafer[["X", "Y"]].drop_duplicates()) != 89:
        raise ValueError("Expected the same 89 sites on every wafer")
    if not groups["lot_number"].nunique().eq(1).all() or not wafer["lot_number"].isin(
        range(1, 11)
    ).all():
        raise ValueError("Each wafer must belong to one lot in 1..10")
    labels = groups.agg(
        lot=("lot_number", "first"),
        n=("si_etch", "size"),
        depth_um=("si_etch", "mean"),
        observed=("postox_thickness_nan", "count"),
    )
    labels["missing"] = labels["n"] - labels.pop("observed")
    observed = wafer.loc[wafer["postox_thickness_nan"].notna()]
    labels["observed_depth_um"] = observed.groupby(KEY)["si_etch"].mean()
    if labels["observed_depth_um"].isna().any():
        raise ValueError("At least one wafer has no observed oxide measurements")
    return labels.reset_index()


def mark_phase(signals: pd.DataFrame) -> np.ndarray:
    """Proxy states from equipment readings, including strict threshold boundaries."""
    power = signals["SourceRFLoadPower"].to_numpy() > 1000
    gas4 = signals["Gas4Flow"].to_numpy()
    gas5 = signals["Gas5Flow"].to_numpy()
    etch = power & (gas5 > 300) & (gas4 < 150)
    passivation = power & (gas4 > 150) & (gas5 < 300)
    return np.select([etch, passivation], ["etch", "pass"], default="other")


def extract_features(signals: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return sensor statistics and a separate timing/phase audit for each log."""
    _check_table(signals, ["time_s", *SENSORS])
    phase = mark_phase(signals)
    if "phase" in signals and not signals["phase"].eq(phase).fillna(False).all():
        raise ValueError("Stored phase disagrees with recomputed sensor thresholds")

    features, audit = [], []
    for key, block in signals.assign(phase=phase).groupby(KEY):
        time = block["time_s"].to_numpy(dtype=float)
        dt = np.diff(time)
        if time[0] != 0 or np.any(dt <= 0):
            raise ValueError(f"{key}: expected strictly increasing time_s starting at zero")
        state = block["phase"].to_numpy()
        masks = {
            "all": np.ones(len(block), dtype=bool),
            "active": state != "other",
            "etch": state == "etch",
            "pass": state == "pass",
        }
        if not masks["etch"].any() or not masks["pass"].any():
            raise ValueError(f"{key}: missing etch or passivation phase")

        readings = block[list(SENSORS)].to_numpy(dtype=float)
        row = {KEY: key}
        for segment, mask in masks.items():
            subset = readings[mask]
            for sensor, column in zip(SENSORS, subset.T):
                row[f"{segment}__{sensor}__mean"] = column.mean()
                row[f"{segment}__{sensor}__std"] = column.std(ddof=0)
        early, late = np.array_split(readings[masks["active"]], 2)
        for sensor, a, b in zip(SENSORS, early.T, late.T):
            row[f"drift__{sensor}__mean"] = b.mean() - a.mean()
            row[f"drift__{sensor}__std"] = b.std(ddof=0) - a.std(ddof=0)
        features.append(row)
        audit.append({
            KEY: key,
            "n_rows": len(time),
            "n_etch": masks["etch"].sum(),
            "n_pass": masks["pass"].sum(),
            "n_other": (state == "other").sum(),
            "duration_s": time[-1],
            "median_dt_s": round(float(np.median(dt)), 3),
            "max_dt_s": round(float(dt.max()), 3),
            "gaps_gt_0p3s": (np.round(dt, 3) > 0.3).sum(),
        })
    return pd.DataFrame(features), pd.DataFrame(audit)


def prepare(
    wafer: pd.DataFrame, signals: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Audit both directions before restricting supervised evaluation to pairs."""
    labels = make_labels(wafer)
    features, audit = extract_features(signals)
    matches = audit.merge(
        labels[[KEY]], how="outer", on=KEY, indicator=True, validate="one_to_one"
    )
    status = matches.pop("_merge").map({
        "left_only": "log_only", "right_only": "label_only", "both": "matched",
    })
    matches.insert(1, "status", status.astype(str))
    return labels, features, matches


def _paired(labels, features):
    if set(features.columns) != {KEY, *FEATURES}:
        raise ValueError("Only experiment_key and the 60 sensor statistics are allowed")
    _check_table(features, FEATURES)
    _check_table(labels, ["lot", "depth_um"])
    paired = labels[[KEY, "lot", "depth_um"]].merge(
        features, on=KEY, how="left", sort=True, validate="one_to_one",
    )
    if paired[FEATURES].isna().any().any():
        raise ValueError("Missing process log for a labeled wafer")
    return paired


def _fit_predict(train, query, model, omit=None):
    if model not in MODELS:
        raise ValueError(f"Unknown model {model}")
    y = train["depth_um"].to_numpy()
    if model == "B0":
        return np.full(len(query), y.mean())
    cols = [
        name for name in FEATURES
        if name.split("__")[0] in MODELS[model] and name.split("__")[1] != omit
    ]
    pipeline = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return pipeline.fit(train[cols], y).predict(query[cols])


def evaluate(
    labels: pd.DataFrame, features: pd.DataFrame, holdout: bool = False
) -> pd.DataFrame:
    """Refit all estimators for each split and retain each prediction."""
    paired = _paired(labels, features)
    rows = []
    for tr, te in splits(paired["lot"].to_numpy(), holdout):
        train, test = paired.iloc[tr], paired.iloc[te]
        for model in MODELS:
            pred = _fit_predict(train, test, model)
            rows.append(test[[KEY, "lot"]].assign(
                model=model, true=test["depth_um"], pred=pred,
                abs_error=(test["depth_um"] - pred).abs(),
            ))
    return pd.concat(rows, ignore_index=True)


def predict_new(
    labels: pd.DataFrame, features: pd.DataFrame, signals: pd.DataFrame, model: str = "B2"
) -> pd.DataFrame:
    """Fit on lots 1–7 and infer directly from new logs without reading their labels."""
    dev = labels.loc[labels["lot"].between(1, 7)]
    train = _paired(dev, features)
    query, _ = extract_features(signals)
    if query[KEY].isin(train[KEY]).any():
        raise ValueError("Refusing to score a training wafer as a new log")
    return query[[KEY]].assign(model=model, pred=_fit_predict(train, query, model))


def missing_sensitivity(labels: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Rescore fixed predictions against observed-site means without refitting."""
    fields = [KEY, "depth_um", "observed_depth_um", "missing"]
    joined = predictions.merge(labels[fields], on=KEY, how="left", validate="many_to_one")
    if joined[fields].isna().any().any():
        raise ValueError("Incomplete labels for sensitivity analysis")
    joined["mae_um"] = (joined["pred"] - joined["depth_um"]).abs()
    joined["observed_mae_um"] = (joined["pred"] - joined["observed_depth_um"]).abs()
    joined["mean_abs_label_shift_um"] = (
        joined["depth_um"] - joined["observed_depth_um"]
    ).abs()
    joined["group"] = np.where(joined["missing"] > 0, "interpolated", "complete")
    combined = pd.concat([joined, joined.assign(group="all")])
    return combined.groupby(["model", "group"], as_index=False).agg(
        n=(KEY, "size"),
        mae_um=("mae_um", "mean"),
        observed_mae_um=("observed_mae_um", "mean"),
        mean_abs_label_shift_um=("mean_abs_label_shift_um", "mean"),
    )


def channel_ablation(labels, features, holdout=False):
    """Drop a channel after phase detection, then refit B4 in each training fold."""
    paired = _paired(labels, features)
    rows = []
    for tr, te in splits(paired["lot"].to_numpy(), holdout):
        train, test = paired.iloc[tr], paired.iloc[te]
        for omit in (None, *SENSORS):
            pred = _fit_predict(train, test, "B4", omit)
            rows.append(test[[KEY, "lot"]].assign(
                omitted=omit or "none", true=test["depth_um"], pred=pred
            ))
    scores = pd.concat(rows)
    reports = []
    for lot, group in [("pooled", scores), *scores.groupby("lot")]:
        by_sensor = {k: metrics(v) for k, v in group.groupby("omitted")}
        for sensor, result in by_sensor.items():
            reports.append(dict(lot=lot, omitted=sensor, **result,
                                delta_mae=result["mae"] - by_sensor["none"]["mae"]))
    return pd.DataFrame(reports)
