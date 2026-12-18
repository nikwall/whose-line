"""Checks on simulated matches with known effects. Run with `python -m pytest`."""
import numpy as np
import pandas as pd

from whoseline.twfe import collapse, fit, largest_component
from whoseline.validate import gain, permutation_test


def simulate(team_sd=2.0, opp_sd=1.0, n_teams=10, n_matches=30, per_side=300, seed=0):
    """Matches between random pairs; y = team effect + opponent effect + ball-bin effect + noise."""
    rng = np.random.default_rng(seed)
    team = rng.normal(0, team_sd, n_teams)
    opp = rng.normal(0, opp_sd, n_teams)
    ball = np.linspace(0, 40, 21)
    rows = []
    for m in range(n_matches):
        h, a = rng.choice(n_teams, 2, replace=False)
        for d, att in ((h, a), (a, h)):
            bins = rng.integers(0, 21, per_side)
            y = team[d] + opp[att] + ball[bins] + rng.normal(0, 5, per_side)
            rows.append(pd.DataFrame({"match": m, "D": d, "A": att, "bin": bins, "y": y}))
    return pd.concat(rows, ignore_index=True), team, opp


def test_cells_reproduce_full_least_squares():
    df, _, _ = simulate(n_matches=12, per_side=80)
    cells = collapse(df, "y", ["bin", "D", "A"], "match")
    f = fit(cells, ["bin", "D", "A"], connect=("D", "A"))
    kept = df[df["D"].isin(f.effects["D"].index) & df["A"].isin(f.effects["A"].index)]
    X = pd.get_dummies(kept[["bin", "D", "A"]].astype(str), drop_first=True).astype(float)
    X.insert(0, "const", 1.0)
    beta, *_ = np.linalg.lstsq(X.to_numpy(), kept["y"].to_numpy(), rcond=None)
    sse = float(((kept["y"].to_numpy() - X.to_numpy() @ beta) ** 2).sum())
    assert abs(sse - f.sse) / sse < 1e-9


def test_known_effects_are_recovered():
    df, team, _ = simulate()
    cells = collapse(df, "y", ["bin", "D", "A"], "match")
    f = fit(cells, ["bin", "D", "A"], connect=("D", "A"), cluster="match")
    est = f.effects["D"].sort_index().to_numpy()
    assert np.corrcoef(est, team[f.effects["D"].sort_index().index])[0, 1] > 0.95
    assert (f.se("D") > 0).all()


def test_fast_lomo_matches_fit():
    from whoseline.twfe import within_ss
    from whoseline.validate import lomo_sse
    df, _, _ = simulate(n_matches=15)
    cells = collapse(df, "y", ["bin", "D", "A"], "match")
    fast = lomo_sse(cells, ["bin", "D", "A"], "match", connect=("D", "A"))
    for g in (0, 7):
        test, train = cells[cells["match"] == g], cells[cells["match"] != g]
        f = fit(train, ["bin", "D", "A"], connect=("D", "A"))
        ybar = (test["s"] / test["n"]).to_numpy()
        sse = within_ss(test) + float((test["n"].to_numpy() * (ybar - f.predict(test)) ** 2).sum())
        assert abs(sse - fast.loc[fast["match"] == g, "sse"].item()) / sse < 1e-9


def test_connectivity():
    a = np.array([0, 0, 1, 5, 5])
    b = np.array([0, 1, 1, 9, 9])
    assert largest_component(a, b).tolist() == [True, True, True, False, False]


def test_out_of_sample_gain_detects_real_effects_and_not_noise():
    df, _, _ = simulate()
    cells = collapse(df, "y", ["bin", "D", "A"], "match")
    real = permutation_test(cells, ["bin", "A"], ["bin", "D", "A"], permute="D", slot=["match", "D"],
                            cluster="match", connect=("D", "A"), draws=99)
    assert real["gain"] > 0 and real["p_value"] <= 0.02

    df0, _, _ = simulate(team_sd=0.0, seed=1)
    cells0 = collapse(df0, "y", ["bin", "D", "A"], "match")
    g0 = gain(cells0, ["bin", "A"], ["bin", "D", "A"], cluster="match", connect=("D", "A"))
    assert g0["gain"] < 0  # pure noise effects make out-of-sample predictions worse


if __name__ == "__main__":  # also runs without pytest: python tests/test_twfe.py
    for name, func in list(globals().items()):
        if name.startswith("test_") and callable(func):
            func()
            print("passed", name)
