"""The two figures of the README, drawn from the tables in results/."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK_2, GRID, BAND = "#191919", "#666666", "#e6e6e6", "#d9d9d9"

plt.rcParams.update({
    # DejaVu Sans ships with matplotlib, so the figures look the same on every machine.
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2,
    "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.facecolor": "white",
})


def fig_rankings(results: Path) -> Path:
    """Raw line height against the team's own effect once ball position and opponent are removed."""
    r = pd.read_csv(results / "team_rankings.csv").sort_values("raw_vs_league_m")
    y = np.arange(len(r))
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvline(0, color=INK_2, lw=0.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.hlines(y, r["effect_tm_m"] - 1.645 * r["se_tm_m"], r["effect_tm_m"] + 1.645 * r["se_tm_m"], color=BLUE, lw=2,
              alpha=0.45)
    ax.scatter(r["raw_vs_league_m"], y, s=46, color=ORANGE, zorder=3, edgecolor="white", lw=1.5,
               label="Raw: mean line height vs league")
    ax.scatter(r["effect_tm_m"], y, s=46, color=BLUE, zorder=4, edgecolor="white", lw=1.5,
               label="Own effect, ball and opponent removed (90% CI)")
    labels = [f"{t}  ({m})" for t, m in zip(r["team"], r["matches"])]
    ax.set_yticks(y, labels)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Metres relative to the league (team's matches in brackets)")
    ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.12), frameon=False, fontsize=8.5, handletextpad=0.3, ncol=2,
              columnspacing=1.2)
    ax.set_title("Most of what looks like a team's high or deep line is the ball and the opponent",
                 loc="left", fontsize=11, color=INK, pad=10)
    out = results / "fig1_rankings.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def fig_out_of_sample(results: Path) -> Path:
    """Out-of-sample gain from each side's team identity, against what random labels produce."""
    t = pd.read_csv(results / "out_of_sample_tests.csv").set_index("label")
    null = pd.read_csv(results / "permutation_null.csv")
    panels = [
        ("Who sets the ball position?", "H3 ball height: defending team | opponent",
         "H3 ball height: attacking team | defender"),
        ("Who sets the line, once the ball position is known?", "H1 line height: defending team | ball, opponent",
         "H2 line height: attacking team | ball, defender"),
    ]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.2, 3.6))
    for ax, (title, d_label, a_label) in zip(axes, panels):
        for row, (name, label) in enumerate((("Defending team", d_label), ("Attacking team", a_label))):
            base = t.loc[label, "mse_small"]
            lo, hi = np.quantile(null[label], [0.025, 0.975]) / base * 100
            obs = t.loc[label, "gain_share"] * 100
            ax.plot([lo, hi], [row, row], color=BAND, lw=9, solid_capstyle="round", zorder=1)
            ax.scatter([obs], [row], s=52, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
            ax.annotate(f"p = {t.loc[label, 'p_value']:.3f}", (obs, row), xytext=(8, -3.5),
                        textcoords="offset points", fontsize=8.5, color=INK_2)
        ax.axvline(0, color=INK_2, lw=0.8)
        ax.set_yticks([0, 1], ["Defending team", "Attacking team"])
        ax.set_ylim(-0.7, 1.7)
        ax.invert_yaxis()
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=4)
        lo_all, hi_all = ax.get_xlim()
        span = hi_all - lo_all
        ax.set_xlim(lo_all, hi_all + 0.18 * span)
    axes[-1].set_xlabel("Reduction in out-of-sample prediction error (% of MSE), held-out matches")
    fig.suptitle("Which team's identity predicts a match the model has not seen?", x=0.01, ha="left",
                 fontsize=11, color=INK)
    fig.text(0.01, -0.06, "Dot: observed gain. Grey band: middle 95% of gains when the same team labels are shuffled across\n"
             "team-matches (999 draws). Shuffled labels make predictions worse, so the band lies mostly below zero.",
             fontsize=8, color=INK_2)
    fig.tight_layout(h_pad=0.8)
    out = results / "fig2_out_of_sample.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def draw_all(shape: pd.DataFrame | None, results: Path) -> list[Path]:
    results = Path(results)
    return [fig_rankings(results), fig_out_of_sample(results)]
