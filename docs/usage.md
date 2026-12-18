# Using whoseline on your own question

Any table in which two kinds of units meet repeatedly works: one row per observation, an outcome, the two unit identifiers, categorical
controls and a cluster (usually the match). The example reproduces the primary test of this project.

```python
import pandas as pd
from whoseline.analysis import add_ball_bins
from whoseline.twfe import collapse, fit, variance_shares
from whoseline.validate import permutation_test

df = add_ball_bins(pd.read_csv("data/shape_2hz.csv.gz").query("oop_phase in ['high_block', 'medium_block', 'low_block']"))

# Cells of identical regressors: exact least squares on far fewer rows.
cells = collapse(df, "line_height", ["ball_bin", "defending_team_id", "attacking_team_id"], "match_id")

# Two-way fixed effects, largest connected group, standard errors clustered by match.
f = fit(cells, ["ball_bin", "defending_team_id", "attacking_team_id"],
        connect=("defending_team_id", "attacking_team_id"), cluster="match_id")
print(f.effects["defending_team_id"].sort_values())
print(variance_shares(cells, f))

# Does the defending team predict held-out matches better than shuffled labels?
test = permutation_test(cells, small=["ball_bin", "attacking_team_id"],
                        big=["ball_bin", "defending_team_id", "attacking_team_id"], permute="defending_team_id",
                        slot=["match_id", "defending_team_id"], cluster="match_id",
                        connect=("defending_team_id", "attacking_team_id"))
print(test["gain_share"], test["p_value"])
```

For defenders and ball carriers, use the `on_ball_engagement` rows of SkillCorner's dynamic events with `player_id` and
`player_in_possession_id` as the two units. For passers and receivers, use `player_possession` rows ending in a pass.
