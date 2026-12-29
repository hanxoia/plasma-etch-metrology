"""Design a common scoring panel before looking at any held-out heights."""

import numpy as np
import pandas as pd


def choose_sites(history, candidates, targets, budget):
    """Greedy decrease of summed target variance under a robust empirical prior."""
    x = np.asarray(history, dtype=float)
    remaining = list(candidates)
    indices = remaining + list(targets)
    if (x.ndim != 2 or len(x) < 2 or not np.isfinite(x).all()
            or not 0 < budget <= len(remaining) or not len(targets)
            or len(set(indices)) != len(indices) or min(indices) < 0 or max(indices) >= x.shape[1]):
        raise ValueError("Need finite training wafers and distinct in-range panels")
    # Cap exceptional readings in the design prior only. Regressions see raw labels.
    mid = np.median(x, axis=0)
    scale = np.maximum(np.median(abs(x - mid), axis=0) * 1.4826, 0.01)
    cov = np.cov(np.clip(x - mid, -4 * scale, 4 * scale), rowvar=False)
    selected = []
    for _ in range(budget):
        denominator = cov.diagonal()[remaining] + 0.01 ** 2
        gain = (cov[np.ix_(targets, remaining)] ** 2).sum(axis=0) / denominator
        j = remaining.pop(int(np.argmax(gain)))
        selected.append(j)
        cov -= np.outer(cov[:, j], cov[j]) / (cov[j, j] + 0.01 ** 2)
    return selected


def spatial_estimate(history, sites, panel, observed, model):
    """Use no unseen measurements. Inputs and predictions are in micrometres."""
    from .spatial import GRID, _huber_ridge

    x, y = history[:, sites], history[:, panel]
    if model == "Huber":
        return _huber_ridge(x, y, observed, 0.01)
    xy = np.asarray(GRID)
    squared = ((xy[:, None] - xy[None, :]) ** 2).sum(axis=2)
    if model == "GP":
        prior = np.exp(-squared / (2 * 38 ** 2))
    elif model == "Graph":
        edges = (squared == 19 ** 2).astype(float)
        prior = np.linalg.inv(np.diag(edges.sum(axis=1) + 0.1) - edges)
    else:
        raise ValueError(model)
    # A training-only spatial template, plus a new-wafer level and a local residual.
    offset = observed - np.median(x, axis=0)
    level = offset.mean(axis=1, keepdims=True)
    coeff = np.linalg.solve(prior[np.ix_(sites, sites)] + 0.01 * np.eye(len(sites)),
                            prior[np.ix_(sites, panel)])
    return np.median(y, axis=0) + level + (offset - level) @ coeff


def reconstruction(survey, random_starts=8):
    """Reserve lots 6–7 for pointwise residual widths, then score lots 8–10."""
    from .spatial import GRID, NINE, _heights, _lots

    heights = _heights(survey, GRID)
    lots = _lots(survey, heights.index)
    train = heights.to_numpy()[lots <= 5]
    valid = heights.to_numpy()[(lots > 5) & (lots <= 7)]
    test = heights.to_numpy()[lots >= 8]
    if not len(valid) or not len(test) or random_starts < 1:
        raise ValueError("Need calibration and evaluation lots and a random reference")
    fixed = list(NINE) + [(38, 0), (-38, 0), (0, 38), (0, -38)]
    candidates = [i for i, (x, y) in enumerate(GRID)
                  if (x % 38 == 0 and y % 38 == 0) or (x, y) in NINE
                  or x*x + y*y == 95**2]
    panel = sorted(set(range(len(GRID))) - set(candidates))
    layouts = {"fixed": [GRID.index(site) for site in fixed],
               "greedy": choose_sites(train, candidates, panel, 13)}
    for seed in range(random_starts):
        layouts[f"random{seed}"] = np.random.default_rng(seed).permutation(candidates)[:13]
    pairs = [GRID[i] for i in panel]
    frames = []
    for layout, order in layouts.items():
        for budget in (5, 9, 13):
            sites = list(order[:budget])
            inputs = np.vstack([valid[:, sites], test[:, sites]])
            corrected, flags = guard_inputs(train[:, sites], inputs)
            for model in ("Huber", "Guarded", "GP", "Graph"):
                guarded = model == "Guarded"
                pred = spatial_estimate(train, sites, panel, corrected if guarded else inputs,
                                        "Huber" if guarded else model)
                cal = abs(pred[:len(valid)] - valid[:, panel])
                rank = min(len(cal), int(np.ceil(0.9 * (len(cal) + 1))))
                width = np.sort(cal, axis=0)[rank - 1]
                estimate = pred[len(valid):]
                errors = abs(estimate - test[:, panel])
                frames.append(pd.DataFrame(dict(
                    lot=np.repeat(lots[lots >= 8], len(panel)), budget=budget,
                    wafer=heights.index[lots >= 8].repeat(len(panel)),
                    target=np.tile(panel, len(test)), model=model, layout=layout,
                    sites=" ".join(str(i) for i in sites),
                    cal_flags=int(flags[:len(valid)].sum()),
                    test_flags=int(flags[len(valid):].sum()),
                    radius=np.tile(np.linalg.norm(pairs, axis=1), len(test)),
                    estimate=estimate.ravel(), errors=errors.ravel(),
                    width=np.tile(width, len(test)), covered=(errors <= width).ravel())))
    return pd.concat(frames, ignore_index=True)


def guard_inputs(history, observed):
    """Check deviations from the training template after removing wafer level."""
    reference = np.median(history, axis=0)
    residual = history - reference
    residual -= np.median(residual, axis=1, keepdims=True)
    scale = 1.4826 * np.median(abs(residual), axis=0)
    template = reference + np.median(observed - reference, axis=1, keepdims=True)
    flags = abs(observed - template) > 6 * np.maximum(scale, .05)
    return np.where(flags, template, observed), flags
