"""Command line: `whoseline reproduce` downloads the data, builds the sample, runs every test and draws the figures."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="whoseline", description=__doc__)
    ap.add_argument("command", choices=["download", "prepare", "analyse", "figures", "reproduce"])
    ap.add_argument("--data-dir", type=Path, default=Path(os.environ.get("WHOSELINE_DATA", "data/skillcorner")),
                    help="folder with SkillCorner's matches.json and matches/ (default: data/skillcorner)")
    ap.add_argument("--results", type=Path, default=Path("results"), help="where tables and figures go")
    ap.add_argument("--draws", type=int, default=999, help="permutation draws per test")
    args = ap.parse_args(argv)

    from . import data
    t0 = time.time()
    cache = Path("data") / "shape_2hz.csv.gz"

    if args.command in ("download", "reproduce"):
        print(f"Downloading SkillCorner open data (commit {data.SKILLCORNER_COMMIT[:7]}) to {args.data_dir}")
        data.download(args.data_dir)
    if args.command in ("prepare", "analyse", "figures", "reproduce"):
        print("Building the 2 Hz sample of defending moments")
        shape = data.build_shape(args.data_dir, cache)
        print(f"  {len(shape):,} moments from {shape['match_id'].nunique()} matches")
    if args.command in ("analyse", "reproduce"):
        from .analysis import run
        run(shape, args.results, draws=args.draws)
    if args.command in ("figures", "reproduce"):
        from .figures import draw_all
        draw_all(shape, args.results)
    print(f"Done in {time.time() - t0:.0f} s. Results in {args.results}/")


if __name__ == "__main__":
    main()
