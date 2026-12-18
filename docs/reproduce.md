# Reproduce

Python 3.10 or newer, about 2 GB of free disk space and an internet connection. No other software is needed.

```bash
git clone https://github.com/nikwall/whose-line.git
cd whose-line
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
whoseline reproduce                # or: python -m whoseline reproduce
```

`whoseline reproduce` does four things:

1. downloads `matches.json` and, for each of the 20 matches, the match sheet, the phases of play and the tracking file from
   [SkillCorner/opendata](https://github.com/SkillCorner/opendata), pinned to commit `4340d27` (about 1.8 GB, into `data/skillcorner/`),
2. reads every fifth tracking frame with the ball in play into one table of defending moments (`data/shape_2hz.csv.gz`, about 1 minute),
3. runs the tests fixed in `ANALYSIS_PLAN.md`, with 999 permutations each (about 9 minutes), and writes the tables to `results/`,
4. draws the two figures into `results/`.

If you already have a clone of SkillCorner's repository with the Git LFS files pulled, skip the download:

```bash
whoseline reproduce --data-dir path/to/opendata/data
```

The single steps are `whoseline download`, `whoseline prepare`, `whoseline analyse` and `whoseline figures`.
`--draws 99` makes a quick run. The tests on simulated data run with `python -m pytest tests` or, without pytest,
`python tests/test_twfe.py`.

## Output

| File | Content |
|---|---|
| `results/out_of_sample_tests.csv` | every pre-registered test: errors of both models, gain, permutation p-value |
| `results/out_of_sample_by_match.csv` | the same gains for each held-out match |
| `results/permutation_null.csv` | the 999 gains with shuffled team labels, per test |
| `results/team_rankings.csv` | raw and adjusted line height per team, standard errors, shrinkage |
| `results/summary.json` | sample sizes, variance decompositions, differences between teams, all tests |
| `results/fig1_rankings.png`, `results/fig2_out_of_sample.png` | the two figures |
