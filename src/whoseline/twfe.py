"""Fixed-effects regression for two kinds of units that keep meeting, with categorical controls.

This is the design of Abowd, Kramarz & Margolis (1999) and Bertrand & Schoar (2003): an outcome is split into
the part that travels with unit a (here the defending team), the part that travels with unit b (the attacking
team) and the part explained by controls (here the ball's position). Because every regressor is categorical,
the observations can be collapsed into cells that share all regressors. Least squares on cell means, weighted
by cell size, gives exactly the coefficients, residual sums and clustered standard errors of the full data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def collapse(df: pd.DataFrame, y: str, factors: list[str], cluster: str) -> pd.DataFrame:
    """Cells of identical regressors within a cluster, with count, sum and sum of squares of y."""
    keys = list(dict.fromkeys([cluster, *factors]))
    d = df.dropna(subset=[y, *keys]).assign(_y2=lambda t: t[y].astype(float) ** 2)
    return d.groupby(keys, observed=True).agg(n=(y, "size"), s=(y, "sum"), ss=("_y2", "sum")).reset_index()


def within_ss(cells: pd.DataFrame) -> float:
    """Squared deviations of observations from their cell mean: the part no model with these regressors explains."""
    return float((cells["ss"] - cells["s"] ** 2 / cells["n"]).sum())


def largest_component(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Boolean mask of rows whose a- and b-units belong to the largest connected group of the a-b network."""
    a_codes, a_lev = pd.factorize(a)
    b_codes, b_lev = pd.factorize(b)
    parent = list(range(len(a_lev) + len(b_lev)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in set(zip(a_codes, b_codes + len(a_lev))):
        parent[find(i)] = find(j)
    roots = np.array([find(i) for i in a_codes])
    counts = pd.Series(roots).value_counts()
    return roots == counts.index[0]


@dataclass
class Fit:
    factors: list[str]
    intercept: float
    effects: dict[str, pd.Series]
    n_obs: int
    sse: float
    tss: float
    n_params: int
    kept_share: float
    vcov: dict[str, pd.DataFrame] = field(default_factory=dict)

    @property
    def r2(self) -> float:
        return 1 - self.sse / self.tss

    def predict(self, cells: pd.DataFrame) -> np.ndarray:
        """Predicted cell means. A level not seen in estimation gets an effect of zero, the estimation mean."""
        yhat = np.full(len(cells), self.intercept)
        for f in self.factors:
            yhat += cells[f].map(self.effects[f]).fillna(0.0).to_numpy()
        return yhat

    def se(self, factor: str) -> pd.Series:
        return pd.Series(np.sqrt(np.diag(self.vcov[factor].to_numpy())), index=self.effects[factor].index)


def fit(cells: pd.DataFrame, factors: list[str], connect: tuple[str, str] | None = None,
        cluster: str | None = None) -> Fit:
    """Weighted least squares on cell means with one set of dummies per factor.

    `connect` names the two unit factors whose network must be connected for their effects to be comparable.
    Estimation then uses the largest connected group. Effects are normalised to a weighted mean of zero.
    With `cluster`, the variance of each factor's effects is clustered by that column (CR1).
    """
    keep = np.ones(len(cells), bool)
    if connect is not None and all(c in factors for c in connect):
        keep = largest_component(cells[connect[0]].to_numpy(), cells[connect[1]].to_numpy())
    c = cells[keep]
    w = c["n"].to_numpy(float)
    ybar = (c["s"] / c["n"]).to_numpy()

    blocks, names, levels = [np.ones((len(c), 1))], [], {}
    for f in factors:
        codes, lev = pd.factorize(c[f], sort=True)
        levels[f] = lev
        d = np.zeros((len(c), len(lev)))
        d[np.arange(len(c)), codes] = 1.0
        blocks.append(d[:, 1:])
        names.append(f)
    X = np.hstack(blocks)
    sw = np.sqrt(w)
    beta, *_ = np.linalg.lstsq(X * sw[:, None], ybar * sw, rcond=None)
    resid = ybar - X @ beta

    n_obs = int(w.sum())
    wss = float((c["ss"] - c["s"] ** 2 / c["n"]).sum())
    sse = wss + float((w * resid ** 2).sum())
    mean = float((w * ybar).sum() / w.sum())
    tss = float(c["ss"].sum() - n_obs * mean ** 2)

    # Full effect vectors (first level = 0), then shift each to a weighted mean of zero.
    effects, transforms, pos, intercept = {}, {}, 1, float(beta[0])
    for f in factors:
        k = len(levels[f])
        full = np.r_[0.0, beta[pos:pos + k - 1]]
        codes = pd.Categorical(c[f], categories=levels[f]).codes
        wl = np.bincount(codes, weights=w, minlength=k) / w.sum()
        shift = float(wl @ full)
        effects[f] = pd.Series(full - shift, index=levels[f])
        intercept += shift
        # Linear map from beta to the normalised effects, for the variance.
        T = np.zeros((k, len(beta)))
        T[1:, pos:pos + k - 1] = np.eye(k - 1)
        T = T - np.outer(np.ones(k), wl @ T)
        transforms[f] = T
        pos += k - 1

    vcov = {}
    if cluster is not None:
        XtWX_inv = np.linalg.pinv((X * w[:, None]).T @ X)
        scores = X * (w * resid)[:, None]
        g = pd.factorize(c[cluster])[0]
        S = np.zeros((g.max() + 1, X.shape[1]))
        np.add.at(S, g, scores)
        G, K = S.shape[0], X.shape[1]
        meat = S.T @ S * (G / (G - 1)) * ((n_obs - 1) / (n_obs - K))
        V = XtWX_inv @ meat @ XtWX_inv
        for f in factors:
            T = transforms[f]
            vcov[f] = pd.DataFrame(T @ V @ T.T, index=levels[f], columns=levels[f])

    return Fit(factors=list(factors), intercept=intercept, effects=effects, n_obs=n_obs, sse=sse, tss=tss,
               n_params=X.shape[1], kept_share=float(w.sum() / cells["n"].sum()), vcov=vcov)


def variance_shares(cells: pd.DataFrame, f: Fit) -> pd.Series:
    """AKM decomposition: shares of Var(y) from each factor's effects, their covariances and the residual."""
    w = cells["n"].to_numpy(float)
    parts = {k: cells[k].map(f.effects[k]).fillna(0.0).to_numpy() for k in f.factors}
    var_y = f.tss / f.n_obs

    def wcov(u, v):
        return float(np.average((u - np.average(u, weights=w)) * (v - np.average(v, weights=w)), weights=w))

    out = {f"Var({k})": wcov(parts[k], parts[k]) / var_y for k in f.factors}
    for i, ki in enumerate(f.factors):
        for kj in f.factors[i + 1:]:
            out[f"2Cov({ki},{kj})"] = 2 * wcov(parts[ki], parts[kj]) / var_y
    out["residual"] = f.sse / f.n_obs / var_y
    return pd.Series(out)
