"""Compare actual and simulated nine-point metrology on matched sites."""
import hashlib

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import DATA, read_data
from .process import KEY, extract_features
from .spatial import GRID, _heights, _lots, _huber_ridge

SITES = tuple((x, y) for x, y in GRID if abs(x) + abs(y) == 76 and x % 38 == 0) + ((0, 0),)
REST = tuple(s for s in GRID if s not in SITES)


def load():
    path = DATA / "nine.csv"
    checksum = hashlib.md5(path.read_bytes(), usedforsecurity=False).hexdigest()
    if checksum != "78515caf25e29e558e1859b92f8a4827":
        raise ValueError("Expected Zenodo v1 nine-point table")
    dense, logs = read_data()
    return dense, pd.read_csv(path), logs


def paired(dense, early, logs):
    early = early.dropna(subset=[KEY])
    x = _heights(early, SITES)
    full = _heights(dense, GRID)
    keys = x.index.intersection(full.index).sort_values()
    lots = _lots(early, keys)
    if not np.array_equal(lots, _lots(dense, keys)):
        raise ValueError("Inconsistent lot IDs")
    features, _ = extract_features(logs)
    process = features.set_index(KEY).loc[keys].filter(regex="^(active|drift)__")
    def depth(frame):
        z = frame.pivot(index=KEY, columns=["X", "Y"], values="si_etch")
        values = z.loc[keys, [(1000*i, 1000*j) for i, j in SITES]].to_numpy()
        if not np.isfinite(values).all():
            raise ValueError("Nonfinite depth on paired grid")
        return values.mean(1)
    return dict(key=keys.to_numpy(), lot=lots, x=x.loc[keys].to_numpy(),
                proxy=full.loc[keys, list(SITES)].to_numpy(),
                target=full.loc[keys, list(REST)].to_numpy(),
                process=process.to_numpy(), early=depth(early), later=depth(dense))


def predict(p, lot, delay):
    train, test = p["lot"] < lot - delay, p["lot"] == lot
    if delay not in (0, 1) or not train.any() or not test.any():
        raise ValueError("Missing historical pairs or invalid horizon")
    x, query = p["x"][train], p["x"][test]
    proxy, target = p["proxy"][train], p["target"][train]
    corrected = query + np.median(proxy - x, axis=0)
    estimates = _huber_ridge(proxy, target, np.vstack((p["proxy"][test], query, corrected)), .01)
    simulated, raw, aligned = np.split(estimates, 3)
    direct = _huber_ridge(x, target, query, .01)

    # Regularize the local shape more strongly than the wafer-level term.
    center = np.median(x, axis=1, keepdims=True)
    level = np.median(target, axis=1, keepdims=True)
    offset = np.median(query, axis=1, keepdims=True)
    baseline = _huber_ridge(center, level, offset, .01)
    residual = _huber_ridge(x-center, target-level, query-offset, 1.)
    template = np.median(target-center, axis=0) + offset
    return dict(A_simulated=simulated, A_raw=raw, A_aligned=aligned, A_direct=direct,
                A_separate=baseline+residual, A_template=template, **virtual(p, train, test))


def virtual(p, train, test):
    # No measurements on the query wafer enter any B estimate.
    def fit(y, alpha):
        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
        return model.fit(p["process"][train], y).predict(p["process"][test])
    early, later = p["early"][train], p["later"][train]
    old = fit(later, 1.)
    return dict(B_raw=old, B_aligned=old + np.median(early-later), B_direct=fit(early, 1.),
                B_residual=old + fit(early-later, 100.))


def harmonized(p, dense, early):
    """Sensitivity only. Do not retroactively redefine the original comparison."""
    rows = []
    for formula, field in [("remaining", "postox_thickness"), ("consumed", "oxide_etch")]:
        q = p.copy()
        for name, table in [("early", early), ("later", dense)]:
            value = table.assign(adjusted=table.stepheight - table[field])
            z = value.pivot(index=KEY, columns=["X", "Y"], values="adjusted")
            q[name] = z.loc[p["key"], [(i*1000, j*1000) for i, j in SITES]].to_numpy().mean(1)
        for delay in (0, 1):
            for lot in (4, 5, 6, 7, 9):
                tr, te = q["lot"] < lot-delay, q["lot"] == lot
                for method, prediction in virtual(q, tr, te).items():
                    rows.append(dict(formula=formula, delay=delay, method=method,
                                     mae=abs(prediction-q["early"][te]).mean()))
    return pd.DataFrame(rows).groupby(["formula", "method", "delay"], as_index=False).mean()


def tables():
    dense, early, logs = load()
    p = paired(dense, early, logs)
    rows = []
    for delay in [0, 1]:
        for lot in (4, 5, 6, 7, 9):
            mask = p["lot"] == lot
            end = int(p["lot"][p["lot"] < lot-delay].max())
            for method, result in predict(p, lot, delay).items():
                truth = p["target" if method.startswith("A_") else "early"][mask]
                delta = (result-truth).reshape(mask.sum(), -1)
                for key, err in zip(p["key"][mask], delta):
                    rows.append(dict(key=key, method=method, delay=delay, lot=lot,
                                     train_end=end, mae=abs(err).mean(), bias=err.mean(),
                                     worst=abs(err).max()))
    frame = pd.DataFrame(rows)
    lots = frame.groupby(["method", "delay", "lot"], as_index=False).agg(
        mae=("mae", "mean"), bias=("bias", "mean"), worst=("worst", "max"), n=("key", "size"))
    summary = lots.groupby(["method", "delay"], as_index=False).agg(
        mae=("mae", "mean"), bias=("bias", "mean"), worst=("mae", "max"))
    contrasts = []
    for delay in [0, 1]:
        by = lots[lots.delay == delay].pivot(index="lot", columns="method", values="mae")
        for method, base in [("A_separate", "A_direct"), ("B_residual", "B_aligned")]:
            difference = by[method]-by[base]
            for dropped in by.index:
                contrasts.append(dict(method=method, baseline=base, delay=delay,
                                      omitted=dropped, delta=difference.drop(dropped).mean()))
    return dict(summary=summary, lots=lots, sensitivity=contrasts, wafer=frame,
                audit=label_audit(dense, early), harmonized=harmonized(p, dense, early))


def label_audit(dense, early):
    rows = []
    for name, table in [("early", early), ("later", dense)]:
        difference = table.stepheight - table.si_etch
        rows.append(dict(table=name, n=len(table),
                         consumed_max=abs(difference - table.oxide_etch).max(),
                         remaining_max=abs(difference - table.postox_thickness).max()))
    return rows


if __name__ == "__main__":
    from .export import transfer
    transfer(tables, ('wafer',))
