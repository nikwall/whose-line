# Whose line is it? Separating a team's own defensive line from the ball and the opponent

**Analytics Cup 2.0 · Football · Defensive positioning.** Video: [YouTube link]. License: MIT.

## The question

How high a team holds its back line is among the first things analysts say about a defense. In the SkillCorner A-League
data, Melbourne City's line in organized defense stands 5.5 meters higher than the league average, and Newcastle's 3.6 meters deeper.
But a back line moves with the ball, and the opponent has a say in where the ball is. So how much of a high or deep line is the team's own?

On the one hand, coaches choose a defensive height, and it should show in every match. On the other hand, a team that is pushed back
will defend deeper without choosing to. Hence, it is unclear how much of the usual ranking is style. I answer
the question with a method from labor economics and test the answer on matches the model has not seen.

## Data and method

I use all 20 matches of the open data (A-League 2024/25, 13 teams). Every fifth tracking frame with the ball in play is one moment.
I keep the 96,729 moments of organized defense, which SkillCorner labels as high, medium or low block. Line height is the distance
from the defending team's own goal line to its deepest outfield player.

Ball position alone, in 5-meter bins, explains 85% of the variance in line height. For the rest, I borrow the design of Abowd, Kramarz &
Margolis (1999) and Bertrand & Schoar (2003). They separate workers or managers from their firms, because people move between firms. Teams meet several opponents, so the same logic separates a defending-team effect from an
attacking-team effect, given the ball.

Such effects are easy to over-read, because moments from one match are far from independent. Therefore I fixed one test in
`ANALYSIS_PLAN.md` before computing it: leave one match out, estimate on the other 19, and predict the line in the held-out match. If a team's own line is real, knowing it from other matches must improve the prediction. A
permutation test shuffles team labels across the 40 team-matches to show what noise achieves.

## Results

![Raw line height against the team's own effect](results/fig1_rankings.png)

**Result 1. Two thirds of the differences between teams are where the ball was.** The last third is the
teams' own effects, and the opponents' direct part is zero.

**Result 2. The opponent helps to set the ball position, and adds nothing beyond it.** Knowing the attacking team improves the
prediction of where the ball is in an unseen match by 1.3% of the error (p = 0.018). Knowing the defending team does not (−0.1%). Once
the ball is known, adding the attacking team makes predictions of line height 3.0% worse (p = 0.35).

**Result 3. A team's own line exists, but it is small (H1 holds).** Defending-team effects improve predictions of unseen matches by
more than shuffled labels do (p = 0.036). However, the gain is 0.03% of the error with the attacking team in the model, and 0.7% against
ball position alone (p = 0.010, an analysis outside the plan). The result holds with 10-meter bins and with all defending moments.
It does not hold in the 47% of moments in which the camera sees the deepest defender (p = 0.067).

![Out-of-sample gains](results/fig2_out_of_sample.png)

How large is the own line? It ranges from +1.7 meters (Sydney FC) to −2.3 meters (Western
Sydney), against a raw range of 9.1 meters. One meter of own line is as much as the ball being 1.8 meters further up the pitch. Of
Melbourne City's 5.5 meters, 4.2 come from where the ball was when it defended. Auckland drops from third to sixth, and Melbourne
Victory, fifth by raw height, has one of the three highest own lines.

## What this means

A raw line-height ranking mostly describes where the ball was while a team defended. Given the ball, a team's own line is typically
about a meter higher or deeper than the league's, and 20 matches are barely enough to see it. Analysts should therefore compare lines
at the same ball position.

Of course, the approach has limitations. Most importantly, teams may influence where the ball is, for example by pressing. In
sample, opponents account for only 19% of the differences in mean ball position. The rest is the defending team or chance, and 20
matches cannot separate the two. Hence, I estimate the line a team holds given the ball, and its whole defensive style may be larger.
Second, each team meets one to seven opponents, so the network is thin. Third, 30% of the defenders' positions are
SkillCorner's estimates for players outside the camera view, and Result 3 weakens with seen defenders only. Deviating from the plan, Figure 1 uses standard errors
from the 40 team-match averages, because clustered ones are too small with so few matches.

## Open source

`whoseline` is a small Python package for any two kinds of units that keep meeting, such as defenders and ball carriers or passers
and receivers. It estimates two-way fixed effects exactly, checks that the network is connected, and runs the leave-one-match-out test
with permutation p-values, 999 of them in about a minute. Example: [docs/usage.md](docs/usage.md).

## Reproduce

You need Python 3.10 or newer and 2 GB of disk space. The data are downloaded from
[SkillCorner/opendata](https://github.com/SkillCorner/opendata), pinned to one commit.

```bash
git clone https://github.com/nikwall/whose-line.git && cd whose-line
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
whoseline reproduce    # download 1.8 GB, build sample (1 min), run tests (10 min), draw figures
```

With an existing clone of SkillCorner's repository: `whoseline reproduce --data-dir path/to/opendata/data`. Tests on simulated data:
`python -m pytest tests`. Output files: [docs/reproduce.md](docs/reproduce.md).

Data: SkillCorner open data, released with PySport. Abowd, Kramarz & Margolis (1999), *Econometrica* 67(2). Bertrand & Schoar (2003),
*Quarterly Journal of Economics* 118(4).
