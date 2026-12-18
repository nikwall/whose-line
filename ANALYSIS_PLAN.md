# Analysis plan

Fixed on 18 December 2026, 06:00 CET, before any out-of-sample result was computed. The git history records the time.

## What I had already seen

Exploratory runs on the same data, all in sample: (i) ball position alone explains 85% of the variance in line height, (ii) defending-team
and attacking-team effects add 0.4% to the explained variance once ball position is controlled for, and (iii) the split-half correlation
of team effects across matches is 0.31 for the defending team and 0.12 for the attacking team (12 teams). Without controls, attacking-team
effects on ball position are stable across matches (r = 0.63) while defending-team effects are not (r = 0.13). None of these runs
predicted a match that the model had not seen.

## Data and sample

SkillCorner A-League 2024/25 open data, 20 matches, 13 teams. One observation is one moment at 2 Hz (every fifth tracking frame) with
the ball in play, in which the defending team has at least nine tracked outfield players and the ball position is known.

The main sample is organised defence: the defending team's SkillCorner out-of-possession phase is high block, medium block or low block.

## Variables

- **Line height**: distance in metres from the defending team's own goal line to its deepest outfield player.
- **Ball height**: distance in metres from the defending team's own goal line to the ball, clipped to [0, 105) and grouped into 5 m bins.
- **Defending team (D)** and **attacking team (A)**: team identifiers.

## Models

All models are linear with fixed effects, estimated by least squares.

| Model | Regressors |
|---|---|
| B | ball-height bins |
| B+A | ball-height bins, attacking team |
| B+D | ball-height bins, defending team |
| B+D+A | ball-height bins, defending team, attacking team |

## Out-of-sample test

Leave one match out. For each of the 20 matches, I estimate each model on the other 19 matches and predict line height for every moment
of the held-out match. A team without an estimable effect in the training matches gets an effect of zero, the training mean. The measure
is the pooled mean squared error (MSE) over all held-out moments.

- **Gain from the defending team**: G_D = MSE(B+A) − MSE(B+D+A).
- **Gain from the attacking team**: G_A = MSE(B+D) − MSE(B+D+A).

Each gain is also reported relative to the MSE of the smaller model and as a difference in root mean squared error, in centimetres.

**Inference.** A permutation test with 999 draws. For G_D, the defending-team labels are reassigned at random across the 40 team-match
slots, so that each team keeps its number of matches while the attacking-team labels stay as they are. For G_A, the attacking-team
labels are reassigned in the same way. The one-sided p-value is (1 + number of draws with a gain at least as large as observed) / 1,000.

## Hypotheses

- **H1 (the team's own line).** G_D > 0 with p < 0.05. This is the primary test.
- **H2 (the opponent once the ball is known).** G_A for line height, reported with its p-value.
- **H3 (who sets the ball position).** The same test with ball height as the outcome, models without ball controls: gains from the
  defending team and from the attacking team.
- **H4 (raw line height).** The same test for line height without ball controls.

## Robustness, reported but not decisive

(i) All defending moments, not only organised defence. (ii) 10 m ball bins. (iii) Only moments in which the deepest defender is detected
by the camera rather than estimated.

## Rankings

Team effects come from model B+D+A on all 20 matches, normalised to a frame-weighted mean of zero, with standard errors clustered by
match. They are shrunk towards zero with an empirical-Bayes factor τ² / (τ² + se²), where τ² is the variance of the estimated effects
minus their mean squared standard error, floored at zero. The raw ranking is each team's mean line height in organised defence relative
to the league mean.

## What I will say in each case

- If H1 holds: once ball position and opponent are accounted for, a small team-specific line height remains, and it carries over to
  matches that the model has not seen.
- If H1 fails: in 20 matches, no team-specific line height survives out of sample, and raw line-height rankings mostly reflect the ball
  and the opponents a team faced.

Either way, the limits are stated: one league, one season, 20 matches, and a thin network of opponents.
