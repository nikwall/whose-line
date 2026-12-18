"""All results of the submission, following ANALYSIS_PLAN.md.

Writes tables to results/ and a machine-readable summary to results/summary.json.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .data import ORGANISED
from .twfe import collapse, fit, variance_shares
from .validate import permutation_test

D, A, CL = "defending_team_id", "attacking_team_id", "match_id"
SLOT = [CL, D]
CONNECT = (D, A)


def add_ball_bins(df: pd.DataFrame, width: float = 5.0) -> pd.DataFrame:
    return df.assign(ball_bin=(df["ball_height"].clip(0, 104.999) // width).astype(int))


def samples(shape: pd.DataFrame) -> dict[str, pd.DataFrame]:
    org = shape[shape["oop_phase"].isin(ORGANISED)]
    return {
        "organised": add_ball_bins(org),
        "all_phases": add_ball_bins(shape),
        "bins_10m": add_ball_bins(org, 10.0),
        "deepest_detected": add_ball_bins(org[org["deepest_detected"].astype(bool)]),
    }


def test(df: pd.DataFrame, y: str, small: list[str], big: list[str], permute: str, draws: int, label: str) -> dict:
    t0 = time.time()
    factors = list(dict.fromkeys(big + small + [D, A]))
    cells = collapse(df, y, factors, CL)
    r = permutation_test(cells, small, big, permute=permute, slot=SLOT, cluster=CL, connect=CONNECT, draws=draws)
    print(f"  {label}: gain {r['gain_share']:+.4%} of MSE, {r['rmse_gain_cm']:+.2f} cm RMSE, "
          f"p = {r['p_value']:.3f} ({time.time() - t0:.0f} s)", flush=True)
    return {"label": label, "outcome": y, "small": "+".join(small), "big": "+".join(big), "permuted": permute,
            "n_obs": int(cells["n"].sum()), "mse_small": r["mse_small"], "mse_big": r["mse_big"],
            "gain_m2": r["gain"], "gain_share": r["gain_share"], "rmse_gain_cm": r["rmse_gain_cm"],
            "p_value": r["p_value"], "null_p95_share": float(np.quantile(r["null"], 0.95) / r["mse_small"]),
            "matches_with_gain": int((r["per_cluster"]["rmse_gain_cm"] > 0).sum()),
            "_per_match": r["per_cluster"].assign(label=label), "_null": r["null"]}


def rankings(org: pd.DataFrame, names: dict) -> tuple[pd.DataFrame, dict]:
    cells = collapse(org, "line_height", ["ball_bin", D, A], CL)
    f = fit(cells, ["ball_bin", D, A], connect=CONNECT, cluster=CL)
    eff, se = f.effects[D], f.se(D)
    tau2 = max(0.0, float(eff.var(ddof=1) - np.mean(se ** 2)))
    shrink = tau2 / (tau2 + se ** 2) if tau2 > 0 else se * 0.0
    raw = org.groupby(D)["line_height"].agg(["mean", "size"])
    matches = org.groupby(D)[CL].nunique()
    out = pd.DataFrame({
        "team": eff.index.map(names), "matches": matches.reindex(eff.index).to_numpy(),
        "frames": raw["size"].reindex(eff.index).to_numpy(),
        "raw_mean_m": raw["mean"].reindex(eff.index).to_numpy(),
        "raw_vs_league_m": (raw["mean"] - org["line_height"].mean()).reindex(eff.index).to_numpy(),
        "effect_m": eff.to_numpy(), "se_m": se.to_numpy(), "shrink": np.asarray(shrink),
    }, index=eff.index)
    out["shrunk_m"] = out["effect_m"] * out["shrink"]
    # Raw difference = ball part + opponent part + own effect (residuals average to zero within each team).
    c = cells.assign(ball_part=cells["ball_bin"].map(f.effects["ball_bin"]), opp_part=cells[A].map(f.effects[A]))
    lb, lo = np.average(c["ball_part"], weights=c["n"]), np.average(c["opp_part"], weights=c["n"])
    parts = c.groupby(D).apply(lambda t: pd.Series({
        "ball_part_m": np.average(t["ball_part"], weights=t["n"]) - lb,
        "opponent_part_m": np.average(t["opp_part"], weights=t["n"]) - lo}), include_groups=False)
    out = out.join(parts)
    out["rank_raw"] = out["raw_vs_league_m"].rank(ascending=False).astype(int)
    out["rank_adjusted"] = out["shrunk_m"].rank(ascending=False, method="first").astype(int)
    tm, tm_info = team_match_effects(org)
    out = out.join(tm)
    info = {"tau_m": float(np.sqrt(tau2)), "r2": f.r2, "n_obs": f.n_obs,
            "variance_shares": variance_shares(cells, f).to_dict(), "team_match": tm_info}
    return out.sort_values("raw_vs_league_m", ascending=False), info


def team_match_effects(org: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Team effects from the 40 team-match averages (added after the plan, see README).

    Step 1: line height on ball-height bins and one effect per team-match. Step 2: the 40 team-match effects on
    defending-team and attacking-team dummies, unweighted. The residual of step 2 is the match-to-match variation
    of a team's line, so its standard errors reflect that the evidence is 40 team-matches, not 96,729 moments.
    Clustered standard errors from the one-step model are too small with one to seven matches per team.
    """
    df = org.assign(slot=org[CL].astype(str) + "_" + org[D].astype(str))
    cells = collapse(df, "line_height", ["ball_bin", "slot", D, A], CL)
    f = fit(cells, ["ball_bin", "slot"])
    sl = cells.groupby("slot").agg(d=(D, "first"), a=(A, "first")).reset_index()
    sl["effect"] = sl["slot"].map(f.effects["slot"])
    dl, al = sorted(sl["d"].unique()), sorted(sl["a"].unique())
    X = np.column_stack([np.ones(len(sl))] + [(sl["d"] == d).to_numpy(float) for d in dl[1:]]
                        + [(sl["a"] == a).to_numpy(float) for a in al[1:]])
    y = sl["effect"].to_numpy()
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ b
    dof = len(y) - np.linalg.matrix_rank(X)
    s2 = float(resid @ resid / dof)
    V = np.linalg.pinv(X.T @ X) * s2
    T = np.zeros((len(dl), X.shape[1]))
    T[1:, 1:len(dl)] = np.eye(len(dl) - 1)
    T = T - T.mean(axis=0)  # effects relative to the average team
    eff, se = T @ b, np.sqrt(np.diag(T @ V @ T.T))
    tau2 = max(0.0, float(np.var(eff, ddof=1) - np.mean(se ** 2)))
    shrink = tau2 / (tau2 + se ** 2)
    out = pd.DataFrame({"effect_tm_m": eff, "se_tm_m": se, "shrink_tm": shrink, "shrunk_tm_m": eff * shrink},
                       index=pd.Index(dl, name=D))
    info = {"team_matches": int(len(y)), "parameters": int(np.linalg.matrix_rank(X)), "residual_dof": int(dof),
            "match_to_match_sd_m": float(np.sqrt(s2)), "tau_m": float(np.sqrt(tau2))}
    return out, info


def between_team_shares(org: pd.DataFrame, rank: pd.DataFrame) -> dict:
    """What the differences between teams consist of (not in the plan, descriptive, in sample).

    Each share is the covariance of a part with the raw team mean, divided by the variance of the raw team mean,
    with teams weighted by their moments. `line_height` splits the raw ranking into ball position, opponents and the
    team's own effect. `ball_position` splits the mean ball position while a team defends into its opponents and
    the remainder attributed to the team itself, which with one to seven matches per team includes chance.
    """
    def share(part, raw, w):
        dm = lambda x: x - np.average(x, weights=w)
        return float(np.sum(w * dm(part) * dm(raw)) / np.sum(w * dm(raw) ** 2))

    w = rank["frames"].to_numpy(float)
    raw = rank["raw_vs_league_m"].to_numpy()
    line = {k: share(rank[c].to_numpy(), raw, w)
            for k, c in (("ball", "ball_part_m"), ("opponent", "opponent_part_m"), ("own", "effect_m"))}
    f = fit(collapse(org, "ball_height", [D, A], CL), [D, A], connect=CONNECT)
    t = org.assign(_opp=org[A].map(f.effects[A]), _own=org[D].map(f.effects[D])).groupby(D).agg(
        raw=("ball_height", "mean"), opponent=("_opp", "mean"), own=("_own", "mean"), n=("_opp", "size"))
    w = t["n"].to_numpy(float)
    ball = {k: share(t[k].to_numpy(), t["raw"].to_numpy(), w) for k in ("opponent", "own")}
    return {"line_height": line, "ball_position": ball}


def run(shape: pd.DataFrame, out_dir: Path, draws: int = 999) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = dict(zip(shape[D], shape["defending_team"]))
    S = samples(shape)
    org = S["organised"]
    B = ["ball_bin"]
    print("Out-of-sample tests (leave one match out, permutation p-values):", flush=True)
    tests = [
        test(org, "line_height", B + [A], B + [D, A], D, draws, "H1 line height: defending team | ball, opponent"),
        test(org, "line_height", B + [D], B + [D, A], A, draws, "H2 line height: attacking team | ball, defender"),
        test(org, "ball_height", [A], [D, A], D, draws, "H3 ball height: defending team | opponent"),
        test(org, "ball_height", [D], [D, A], A, draws, "H3 ball height: attacking team | defender"),
        test(org, "line_height", [A], [D, A], D, draws, "H4 raw line height: defending team | opponent"),
        test(org, "line_height", [D], [D, A], A, draws, "H4 raw line height: attacking team | defender"),
    ]
    for key in ("all_phases", "bins_10m", "deepest_detected"):
        tests.append(test(S[key], "line_height", B + [A], B + [D, A], D, draws, f"Robustness H1 ({key})"))
    # Not in the plan: each side alone against ball position only (see README).
    tests.append(test(org, "line_height", B, B + [D], D, draws, "Exploratory: defending team | ball"))
    tests.append(test(org, "line_height", B, B + [A], A, draws, "Exploratory: attacking team | ball"))

    table = pd.DataFrame([{k: v for k, v in t.items() if not k.startswith("_")} for t in tests])
    table.to_csv(out_dir / "out_of_sample_tests.csv", index=False)
    pd.concat([t["_per_match"] for t in tests]).to_csv(out_dir / "out_of_sample_by_match.csv", index=False)
    pd.DataFrame({t["label"]: t["_null"] for t in tests}).to_csv(out_dir / "permutation_null.csv", index=False)

    rank, info = rankings(org, names)
    rank.to_csv(out_dir / "team_rankings.csv", index_label=D)

    # Full-sample fits for the descriptive numbers in the README.
    descr = {}
    for label, y, factors in (("line_B", "line_height", B), ("line_BDA", "line_height", B + [D, A]),
                              ("line_DA", "line_height", [D, A]), ("ball_DA", "ball_height", [D, A])):
        cells = collapse(org, y, list(dict.fromkeys(factors + [D, A])), CL)
        f = fit(cells, factors, connect=CONNECT if D in factors and A in factors else None)
        descr[label] = {"r2": f.r2, "n_obs": f.n_obs, "variance_shares": variance_shares(cells, f).to_dict()}

    summary = {
        "sample": {"moments_all": int(len(S["all_phases"])), "moments_organised": int(len(org)),
                   "matches": int(org[CL].nunique()), "teams": int(org[D].nunique()),
                   "minutes_organised": float(len(org) / 2 / 60)},
        "tests": table.to_dict(orient="records"), "rankings": info, "full_sample_fits": descr,
        "between_team_shares": between_team_shares(org, rank), "draws": draws,
    }
    with open(out_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    return summary
