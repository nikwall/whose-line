"""Out-of-sample checks: does a unit's estimated effect predict a match the model has not seen?

Leave one cluster (match) out, estimate on the rest, predict the held-out match, and compare the prediction
error of a model with a set of effects to the same model without them. A permutation test reassigns the unit
labels at random across team-match slots to show what gain pure noise would produce.

The loops run on integer codes with numpy, so that 999 permutations of 20 held-out matches take seconds.
The estimates are the same as `twfe.fit` (tested).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class _Cells:
    """Cell table as integer codes."""

    def __init__(self, cells: pd.DataFrame, factors: list[str], cluster: str):
        self.factors = list(factors)
        self.codes = {f: pd.factorize(cells[f], sort=True) for f in factors}
        self.n = cells["n"].to_numpy(float)
        self.s = cells["s"].to_numpy(float)
        self.ybar = self.s / self.n
        self.within = cells["ss"].to_numpy(float) - self.s ** 2 / self.n
        self.cl, self.cl_levels = pd.factorize(cells[cluster], sort=True)


def _largest_component(a: np.ndarray, b: np.ndarray, na: int) -> np.ndarray:
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in set(zip(a.tolist(), (b + na).tolist())):
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in a.tolist()])
    vals, counts = np.unique(roots, return_counts=True)
    return roots == vals[np.argmax(counts)]


def _fit_predict(codes: list[np.ndarray], nlev: list[int], w: np.ndarray, ybar: np.ndarray,
                 train: np.ndarray, test: np.ndarray, connect: tuple[int, int] | None) -> np.ndarray:
    """Weighted LS on the training cells, prediction for the test cells (unseen levels get zero)."""
    tr = np.flatnonzero(train)
    if connect is not None:
        i, j = connect
        tr = tr[_largest_component(codes[i][tr], codes[j][tr], nlev[i])]
    wt, yt = w[tr], ybar[tr]
    cols, maps = [np.ones(len(tr))], []
    for c, k in zip(codes, nlev):
        present = np.unique(c[tr])
        idx = np.full(k, -1)
        idx[present] = np.arange(len(present))
        local = idx[c[tr]]
        d = np.zeros((len(tr), len(present)))
        d[np.arange(len(tr)), local] = 1.0
        cols.append(d[:, 1:])
        maps.append((present, idx, local))
    X = np.hstack([cols[0][:, None]] + cols[1:])
    sw = np.sqrt(wt)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], yt * sw, rcond=None)

    yhat = np.full(test.sum(), beta[0])
    pos = 1
    for c, (present, idx, local) in zip(codes, maps):
        m = len(present)
        eff = np.r_[0.0, beta[pos:pos + m - 1]]
        shift = np.bincount(local, weights=wt, minlength=m) @ eff / wt.sum()
        eff = eff - shift
        yhat += shift
        li = idx[c[test]]
        yhat += np.where(li >= 0, eff[np.maximum(li, 0)], 0.0)
        pos += m - 1
    return yhat


def _lomo_sse_total(C: _Cells, codes: list[np.ndarray], nlev: list[int], connect) -> np.ndarray:
    out = np.empty(len(C.cl_levels))
    for g in range(len(C.cl_levels)):
        test = C.cl == g
        yhat = _fit_predict(codes, nlev, C.n, C.ybar, ~test, test, connect)
        out[g] = C.within[test].sum() + (C.n[test] * (C.ybar[test] - yhat) ** 2).sum()
    return out


def _model(C: _Cells, factors: list[str], connect: tuple[str, str] | None, override: dict | None = None):
    codes = [(override or {}).get(f, C.codes[f][0]) for f in factors]
    nlev = [len(C.codes[f][1]) for f in factors]
    con = None
    if connect is not None and all(c in factors for c in connect):
        con = (factors.index(connect[0]), factors.index(connect[1]))
    return codes, nlev, con


def lomo_sse(cells: pd.DataFrame, factors: list[str], cluster: str,
             connect: tuple[str, str] | None = None) -> pd.DataFrame:
    """Per held-out cluster: observations and out-of-sample sum of squared errors of one model."""
    C = _Cells(cells, factors, cluster)
    sse = _lomo_sse_total(C, *_model(C, factors, connect))
    n = np.bincount(C.cl, weights=C.n)
    return pd.DataFrame({cluster: C.cl_levels, "n": n.astype(int), "sse": sse})


def gain(cells: pd.DataFrame, small: list[str], big: list[str], cluster: str,
         connect: tuple[str, str] | None = None) -> dict:
    """Out-of-sample gain from adding the effects in `big` but not in `small`."""
    s = lomo_sse(cells, small, cluster, connect)
    b = lomo_sse(cells, big, cluster, connect)
    n = s["n"].sum()
    mse_s, mse_b = s["sse"].sum() / n, b["sse"].sum() / n
    per = s[[cluster, "n"]].assign(mse_small=s["sse"] / s["n"], mse_big=b["sse"] / b["n"])
    per["rmse_gain_cm"] = 100 * (np.sqrt(per["mse_small"]) - np.sqrt(per["mse_big"]))
    return {"mse_small": mse_s, "mse_big": mse_b, "gain": mse_s - mse_b, "gain_share": (mse_s - mse_b) / mse_s,
            "rmse_gain_cm": 100 * (np.sqrt(mse_s) - np.sqrt(mse_b)), "per_cluster": per}


def permutation_test(cells: pd.DataFrame, small: list[str], big: list[str], permute: str, slot: list[str],
                     cluster: str, connect: tuple[str, str] | None = None, draws: int = 999,
                     seed: int = 2026) -> dict:
    """Observed out-of-sample gain and its one-sided permutation p-value.

    The labels in `permute` are reassigned at random across slots (for example team-match pairs), so that
    each label keeps the number of slots it occupies. The smaller model must not contain `permute`.
    """
    if permute in small:
        raise ValueError("the permuted factor must be the one that is added")
    observed = gain(cells, small, big, cluster, connect)
    factors = list(dict.fromkeys(big + slot))
    C = _Cells(cells, factors, cluster)
    base = _lomo_sse_total(C, *_model(C, small, connect)).sum()

    slot_id = pd.factorize(pd.MultiIndex.from_frame(cells[slot]))[0]
    label_code = C.codes[permute][0]
    slot_label = np.empty(slot_id.max() + 1, dtype=label_code.dtype)
    slot_label[slot_id] = label_code
    if not (slot_label[slot_id] == label_code).all():
        raise ValueError("each slot must carry exactly one label")

    rng = np.random.default_rng(seed)
    total = C.n.sum()
    null = np.empty(draws)
    for i in range(draws):
        new = rng.permutation(slot_label)[slot_id]
        sse = _lomo_sse_total(C, *_model(C, big, connect, override={permute: new})).sum()
        null[i] = (base - sse) / total
    p = (1 + int((null >= observed["gain"]).sum())) / (draws + 1)
    return {**observed, "p_value": p, "null": null}
