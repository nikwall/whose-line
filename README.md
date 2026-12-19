# Whose line is it? Separating a team's own defensive line from the ball and the opponent

**Analytics Cup 2.0 · Football · Defensive positioning.** Video: https://youtu.be/srvlWzTE5vw. License: MIT.

## The question

In the SkillCorner A-League data, Melbourne City's back line stands 38 meters from its own goal, and Melbourne Victory's stands at 34.
Does that mean City is the braver team?
The four meters can have three reasons: the Team iself, the ball, or the opponent.

The answer matters for clubs.
The team's own share will return next week, but the opponent will be a new one, and the ball might be somewhere else as well.
Hence, a coach who judges the last match or plans the next one needs to know how much of a high line is the team's own.
I answer this question with a method from economics to disentangle effects that jointly cause an observation. I test the answer on matches the model has not seen.

## Data and method

Tracking data show the position of every player ten times a second.
I use all 20 matches of the open data (A-League 2024/25, 13 teams) and every fifth frame with the ball in play.
I keep the 96,729 moments of organized defense, which SkillCorner labels as high, medium or low block.
Line height is the distance from the defending team's own goal line to its deepest outfield player.

The ball matters a lot: its position alone, in 5-meter bins, explains 85% of the variance in line height.
When the ball moves ten meters, the line moves about five.

For the rest, I borrow the design of Abowd, Kramarz & Margolis (1999).
They show that effects of workers can be separated from those of their firms as soon as some workers are observed at more than one firm.
Teams change opponents, so the same logic separates a defending-team effect from an attacking-team effect, given the ball.

Such effects are easy to over-read, because moments from one match are far from independent.
Therefore, I fixed one test in `ANALYSIS_PLAN.md` before computing it.
I leave one match out and predict its lines from the other 19.
Then I deal out the team names at random across the 40 team-matches and predict again, 999 times.
If teams did not matter, random names would do just as well.

## Results

![Raw line height against the team's own effect](results/fig1_rankings.png)

**Result 1. One third is the team itself, two thirds are the position of the ball.**
Take two teams whose lines are three meters apart.
On average, one meter comes from the team, two come from where the ball was, and the opponent adds almost nothing directly (35%, 67% and −1%).

**Result 2. The opponent helps to decide where the ball is.**
Knowing the attacking team improves the prediction of the ball's position in an unseen match (p = 0.018).
Once the ball is known, the attacking team does not improve the prediction of the line (p = 0.35).

**Result 3. The team's part is likely, not proven.**
The right names predict unseen matches better than random names in 964 of 999 rounds (p = 0.036), so the planned test is passed.
However, the gain is small: 0.03% of the error with the attacking team in the model, and 0.7% against the ball alone (p = 0.010, an analysis outside the plan).
The result holds with 10-meter bins and with all defending moments.
It does not hold in the 47% of moments in which the camera sees the deepest defender.
There, the right names win 933 rounds (p = 0.067), and the gain itself is negative.

![Out-of-sample gains](results/fig2_out_of_sample.png)

**Back to Melbourne.**
The whole difference between City and Victory is caused by the position of the ball.
While City defended, the ball was on average 63 meters from its goal, compared with 55 meters for Victory.
At the same ball position, both lines stand at 34 meters.
Hence, City does not look braver.

## What clubs can do with it

**After a match:** Central Coast stood 2.2 meters deeper than the average team.
Of these, only 0.3 from the team itself, 1.5 meters come from the position of ball, and 0.4 from the opponents.
The staff, fans, and media should therefore rather ask how the ball got there before they blame the defenders.

**Before a match:** If a team brings the ball ten meters closer to the other goal, it can expect the other line about five meters deeper.

## Limitations

Most importantly, teams may influence where the ball is, for example by pressing.
Opponents account for only 19% of the differences in mean ball position.
The rest is the defending team or chance, and 20 matches cannot separate the two.
Hence, I estimate the line a team holds given the ball, and its whole defensive style may be larger.
Second, each team meets one to seven opponents, so the network is thin.
Third, 30% of the defenders' positions are SkillCorner's estimates for players outside the camera view.
Deviating from the plan, Figure 1 uses standard errors from the 40 team-match averages, because clustered ones are too small with so few matches.

## Open source

`whoseline` is a Python package for any two kinds of units that keep meeting, such as passers and receivers.
It estimates two-way fixed effects, checks that the network is connected, and runs the leave-one-match-out test.
Example: [docs/usage.md](docs/usage.md).

## Reproduce

You need Python 3.10 or newer and 2 GB of disk space.
The data are downloaded from [SkillCorner/opendata](https://github.com/SkillCorner/opendata), pinned to one commit.

```bash
git clone https://github.com/nikwall/whose-line.git && cd whose-line
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
whoseline reproduce    # download 1.8 GB, build sample (1 min), run tests (10 min), draw figures
```

More options and output files: [docs/reproduce.md](docs/reproduce.md).

Data: SkillCorner open data, released with PySport. Abowd, Kramarz & Margolis (1999), *Econometrica* 67(2).
