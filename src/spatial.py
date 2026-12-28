"""Sparse step-height reconstruction on the 89-site wafer survey."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from .evaluation import splits

FIVE = ((0, 0), (-76, 0), (76, 0), (0, -76), (0, 76))
NINE = FIVE + ((-57, -57), (-57, 57), (57, -57), (57, 57))
# The survey follows a 19 mm lattice clipped to the 100 mm radius.
_AXIS = range(-95, 96, 19)
GRID = tuple((x, y) for y in _AXIS for x in _AXIS if x * x + y * y <= 100**2)
TARGETS = tuple(point for point in GRID if point not in NINE)
MODELS = {
    "A0": (NINE, "template"),
    "A1": (NINE, "ridge"),
    "A2": (FIVE, "ridge"),
    "A3": (FIVE, "template"),
    "A4": (NINE, "weak"),
    "A5": (NINE, "robust_weak"),
    "A6": (NINE, "robust"),
}


def _heights(rows: pd.DataFrame, sites: tuple) -> pd.DataFrame:
    """Return wafers x sites, with the site order fixed by coordinate labels."""
    required = ["experiment_key", "X", "Y", "stepheight"]
    if rows.empty or not rows.columns.is_unique or not set(required).issubset(rows.columns):
        raise ValueError(f"Expected non-empty input with unique columns including {required}")
    data = rows[required].copy()
    if data.experiment_key.isna().any() or data.experiment_key.eq("").any():
        raise ValueError("Missing experiment_key")
    for col in ("X", "Y", "stepheight"):
        if not pd.api.types.is_numeric_dtype(data[col]) or not np.isfinite(
            data[col].to_numpy(dtype=float, na_value=np.nan)
        ).all():
            raise ValueError(f"{col} must contain finite numeric values")
    if data.duplicated(["experiment_key", "X", "Y"]).any():
        raise ValueError("Duplicate (experiment_key, X, Y) reading")
    data["x_mm"] = data.X / 1000
    data["y_mm"] = data.Y / 1000
    matrix = data.pivot(index="experiment_key", columns=["x_mm", "y_mm"], values="stepheight")
    if set(matrix.columns) != set(sites) or matrix.isna().any().any():
        raise ValueError(f"Expected exactly {len(sites)} fixed sites per wafer. Check X,Y in µm.")
    return matrix.loc[:, list(sites)].sort_index()


def _lots(rows: pd.DataFrame, keys: pd.Index) -> np.ndarray:
    if "lot_number" not in rows or not rows.lot_number.isin(range(1, 11)).all():
        raise ValueError("Expected lot_number in 1–10")
    groups = rows.groupby("experiment_key").lot_number
    if not groups.nunique().eq(1).all():
        raise ValueError("Each wafer must belong to exactly one lot")
    return groups.first().loc[keys].to_numpy(dtype=int)


def _huber_ridge(x, y, query, alpha):
    """Fit independent robust regressions at all target sites in parallel."""
    # A common offset per input and output keeps the unpenalized intercept stable.
    center = x.mean(axis=0)
    design = np.column_stack([x - center, np.ones(len(x))])
    test = np.column_stack([query - center, np.ones(len(query))])
    penalty = np.eye(design.shape[1]) * alpha
    penalty[-1, -1] = 0
    level = y.mean(axis=0)
    target = y - level
    coef = np.linalg.solve(design.T @ design + penalty, design.T @ target)
    residual = target - design @ coef
    mad = np.median(abs(residual - np.median(residual, axis=0)), axis=0)
    cutoff = np.maximum(1e-6, 1.345 * 1.4826 * mad)
    for _ in range(40):
        # Each target downweights its own residuals. No wafer or label is removed.
        weight = cutoff / np.maximum(cutoff, abs(residual))
        weighted_t = design.T[None, :, :] * weight.T[:, None, :]
        lhs = weighted_t @ design + penalty
        rhs = weighted_t @ target.T[:, :, None]
        update = np.linalg.solve(lhs, rhs)[:, :, 0].T
        change = np.max(abs(update - coef))
        coef = update
        if change < 1e-9:
            break
        residual = target - design @ coef
    return level + test @ coef


def _reconstruct(train: pd.DataFrame, observed: pd.DataFrame, model: str) -> np.ndarray:
    sites, method = MODELS[model]
    x = train.loc[:, list(sites)].to_numpy(dtype=float)
    y = train.loc[:, list(TARGETS)].to_numpy(dtype=float)
    query = observed.loc[:, list(sites)].to_numpy(dtype=float)
    if method == "template":
        offset = (query - x.mean(axis=0)).mean(axis=1, keepdims=True)
        return y.mean(axis=0) + offset
    alpha = 0.01 if method.endswith("weak") else 1.0
    if method.startswith("robust"):
        return _huber_ridge(x, y, query, alpha)
    return Ridge(alpha=alpha, fit_intercept=True).fit(x, y).predict(query)


def _long(keys: pd.Index, estimates: np.ndarray) -> pd.DataFrame:
    x, y = np.asarray(TARGETS).T
    return pd.DataFrame({
        "experiment_key": keys.repeat(len(TARGETS)),
        "x_mm": np.tile(x, len(keys)),
        "y_mm": np.tile(y, len(keys)),
        "pred": estimates.ravel(),
    })


def predict(train: pd.DataFrame, observed: pd.DataFrame, model: str = "A1") -> pd.DataFrame:
    """Fit on full wafers, then estimate 80 hidden heights on new sparse wafers.

    Both frames contain experiment_key, X, Y and stepheight. X and Y are in
    micrometres as in wafer.csv. Supply only the 5 or 9 observed rows per new
    wafer. The output coordinates are in mm and predictions in micrometres.
    """
    if model not in MODELS:
        raise ValueError(f"Choose one of {list(MODELS)}")
    full = _heights(train, GRID)
    sparse = _heights(observed, MODELS[model][0])
    if not full.index.intersection(sparse.index).empty:
        raise ValueError("Training and new wafers must have disjoint experiment keys")
    return _long(sparse.index, _reconstruct(full, sparse, model))


def evaluate(wafer: pd.DataFrame, holdout: bool = False) -> pd.DataFrame:
    """Score all methods on the same 80 hidden sites in every evaluation wafer."""
    full = _heights(wafer, GRID)
    lots = _lots(wafer, full.index)
    frames = []
    for tr, te in splits(lots, holdout):
        train, test = full.iloc[tr], full.iloc[te]
        truth = test.loc[:, list(TARGETS)].to_numpy().ravel()
        for model, (sites, _) in MODELS.items():
            observed = test.loc[:, list(sites)]
            scores = _long(test.index, _reconstruct(train, observed, model))
            scores.insert(1, "lot", np.repeat(lots[te], len(TARGETS)))
            scores.insert(2, "model", model)
            scores.insert(5, "true", truth)
            scores["abs_error"] = (scores.pred - scores.true).abs()
            frames.append(scores)
    return pd.concat(frames, ignore_index=True)


def worst_case(wafer: pd.DataFrame, scores: pd.DataFrame, model: str = "A1") -> dict:
    """Audit a maximum absolute error against its neighbours and training fold."""
    part = scores.loc[scores.model.eq(model)]
    if part.empty:
        raise ValueError(f"No rows for model {model}")
    case = part.nlargest(1, "abs_error").iloc[0].to_dict()
    x, y, key = case["x_mm"], case["y_mm"], case["experiment_key"]
    full = _heights(wafer, GRID)
    lots = _lots(wafer, full.index)
    same_site = full[(x, y)]
    if not np.isclose(same_site.at[key], case["true"], rtol=0, atol=1e-7):
        raise ValueError("Reported measurement differs from source")
    # Exclude the validation lot in development, and all lots 8–10 in both modes.
    history = same_site[(lots <= 7) & (lots != case["lot"])]
    case["training_site"] = {
        "n": len(history), "min": float(history.min()),
        "median": float(history.median()), "max": float(history.max()),
    }
    case["neighbors"] = [
        {"x_mm": i, "y_mm": j, "stepheight": float(full.at[key, (i, j)])}
        for i, j in GRID if 0 < max(abs(i - x), abs(j - y)) <= 19
    ]
    return case


def probe_sensitivity(wafer, holdout=False, models=("A1", "A4", "A5", "A6"), shift=0.1):
    """Perturb one observed site at a time in both directions after splitting."""
    if not np.isfinite(shift) or shift <= 0:
        raise ValueError("shift must be positive and finite")
    full = _heights(wafer, GRID)
    lots = _lots(wafer, full.index)
    rows = []
    for tr, te in splits(lots, holdout):
        for model in models:
            sites, _ = MODELS[model]
            observed = full.iloc[te].loc[:, list(sites)]
            # Fit just once for all counterfactuals within a fold.
            blocks = [observed]
            for site in sites:
                for offset in (shift, -shift):
                    changed = observed.copy()
                    changed[site] += offset
                    blocks.append(changed)
            pred = _reconstruct(full.iloc[tr], pd.concat(blocks), model)
            pred = pred.reshape(len(blocks), len(te), len(TARGETS))
            truth = full.iloc[te].loc[:, list(TARGETS)].to_numpy()
            for i, (x, y) in enumerate(sites):
                perturbed = pred[1+2*i:3+2*i]
                change = abs(perturbed - pred[0])
                rows.append(dict(model=model, x_mm=x, y_mm=y, shift_um=shift,
                                 n=change.size, change=change.sum(), max_change=change.max(),
                                 error=abs(perturbed - truth).sum()))
    result = pd.DataFrame(rows).groupby(
        ["model", "x_mm", "y_mm", "shift_um"], as_index=False
    ).agg(n=("n", "sum"), change=("change", "sum"), max_change=("max_change", "max"),
          error=("error", "sum"))
    result["mean_change"] = result.pop("change") / result.n
    result["mae"] = result.pop("error") / result.n
    return result
