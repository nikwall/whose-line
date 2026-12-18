"""Get the SkillCorner open data and turn the tracking into one row per defending moment.

The data are never stored in this repository. `download` fetches the files this project needs from
SkillCorner's public GitHub repository, pinned to one commit so that the numbers stay reproducible.
`build_shape` then reads each match once and keeps every fifth frame (2 Hz) with the ball in play.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

# SkillCorner/opendata at the commit used for the Analytics Cup 2.0 results (December 2026).
SKILLCORNER_COMMIT = "4340d274572876239c154c90bc507a9b3250a656"
RAW_URL = f"https://raw.githubusercontent.com/SkillCorner/opendata/{SKILLCORNER_COMMIT}/data"
LFS_URL = f"https://media.githubusercontent.com/media/SkillCorner/opendata/{SKILLCORNER_COMMIT}/data"

SAMPLE_EVERY = 5  # tracking runs at 10 frames per second, so every fifth frame is 2 Hz
MIN_OUTFIELD = 9  # moments with fewer tracked outfield defenders are dropped
ORGANISED = ("high_block", "medium_block", "low_block")
_FRAME = re.compile(rb'^\{"frame":\s*(\d+)')


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #


def _fetch(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, length=1 << 20)
    tmp.replace(dest)


def download(data_dir: Path) -> None:
    """Fetch matches.json and, per match, match.json, phases of play and tracking (about 1.8 GB in total)."""
    data_dir = Path(data_dir)
    index = data_dir / "matches.json"
    if not index.exists():
        _fetch(f"{RAW_URL}/matches.json", index)
    for mid in match_ids(data_dir):
        for suffix, base in (("match.json", RAW_URL), ("phases_of_play.csv", RAW_URL),
                             ("tracking_extrapolated.jsonl", LFS_URL)):
            dest = data_dir / "matches" / str(mid) / f"{mid}_{suffix}"
            if dest.exists() and not _is_lfs_pointer(dest):
                continue
            print(f"  downloading {dest.name}", flush=True)
            _fetch(f"{base}/matches/{mid}/{mid}_{suffix}", dest)


def _is_lfs_pointer(path: Path) -> bool:
    with open(path, "rb") as f:
        return f.read(40).startswith(b"version https://git-lfs")


def check_data(data_dir: Path) -> None:
    data_dir = Path(data_dir)
    if not (data_dir / "matches.json").exists():
        sys.exit(f"No SkillCorner data in {data_dir}. Run `whoseline download` first, or pass --data-dir.")
    for mid in match_ids(data_dir):
        path = data_dir / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl"
        if not path.exists():
            sys.exit(f"{path} is missing. Run `whoseline download`.")
        if _is_lfs_pointer(path):
            sys.exit(f"{path} is a Git LFS pointer, not the data. Run `whoseline download` or `git lfs pull`.")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def match_ids(data_dir: Path) -> list[int]:
    with open(Path(data_dir) / "matches.json", encoding="utf-8") as f:
        return sorted(int(m["id"]) for m in json.load(f))


def load_meta(data_dir: Path, mid: int) -> dict:
    with open(Path(data_dir) / "matches" / str(mid) / f"{mid}_match.json", encoding="utf-8") as f:
        return json.load(f)


def team_names(data_dir: Path) -> dict[int, str]:
    names = {}
    for mid in match_ids(data_dir):
        meta = load_meta(data_dir, mid)
        for side in ("home_team", "away_team"):
            names[meta[side]["id"]] = meta[side]["short_name"]
    return names


def _phase_index(frames: np.ndarray, starts: np.ndarray, ends: np.ndarray) -> np.ndarray:
    idx = np.searchsorted(starts, frames, side="right") - 1
    inside = idx >= 0
    inside[inside] = frames[inside] <= ends[idx[inside]]
    return np.where(inside, idx, -1)


# --------------------------------------------------------------------------- #
# Defending shape at 2 Hz
# --------------------------------------------------------------------------- #


def shape_for_match(data_dir: Path, mid: int) -> pd.DataFrame:
    """One row per sampled moment with the ball in play: the defending team's outfield shape and the ball.

    Coordinates are turned so that the defending team's own goal line is at 0 and the opposite goal line at the
    pitch length. Heights are therefore metres from the defending team's own goal line.
    """
    data_dir = Path(data_dir)
    meta = load_meta(data_dir, mid)
    home_id, away_id = meta["home_team"]["id"], meta["away_team"]["id"]
    half_length = float(meta["pitch_length"]) / 2
    home_attacks_up = {p + 1: side == "left_to_right" for p, side in enumerate(meta["home_team_side"])}
    team_of = {p["id"]: p["team_id"] for p in meta["players"]}
    goalkeepers = {p["id"] for p in meta["players"] if (p.get("player_role") or {}).get("acronym") == "GK"}

    ph = pd.read_csv(data_dir / "matches" / str(mid) / f"{mid}_phases_of_play.csv")
    ph = ph.sort_values("frame_start").reset_index(drop=True)
    starts, ends = ph["frame_start"].to_numpy(), ph["frame_end"].to_numpy()
    in_poss = ph["team_in_possession_id"].to_numpy()
    oop_type = ph["team_out_of_possession_phase_type"].to_numpy()

    rows = []
    path = data_dir / "matches" / str(mid) / f"{mid}_tracking_extrapolated.jsonl"
    with open(path, "rb") as f:
        for line in f:
            m = _FRAME.match(line)
            if m is None or int(m.group(1)) % SAMPLE_EVERY:
                continue
            frame = int(m.group(1))
            k = _phase_index(np.array([frame]), starts, ends)[0]
            if k < 0:
                continue  # ball not in play
            d = json.loads(line)
            period, players = d.get("period"), d.get("player_data") or []
            ball_x = (d.get("ball_data") or {}).get("x")
            if period not in home_attacks_up or not players or ball_x is None:
                continue
            defending = away_id if in_poss[k] == home_id else home_id
            up = home_attacks_up[period] if defending == home_id else not home_attacks_up[period]
            flip = 1.0 if up else -1.0
            pts = [(flip * p["x"], flip * p["y"], bool(p.get("is_detected"))) for p in players
                   if team_of.get(p["player_id"]) == defending and p["player_id"] not in goalkeepers]
            if len(pts) < MIN_OUTFIELD:
                continue
            xs = np.array([p[0] for p in pts])
            ys = np.array([p[1] for p in pts])
            deepest = int(np.argmin(xs))
            rows.append((mid, frame, period, defending, in_poss[k], oop_type[k], len(pts),
                         float(np.mean([p[2] for p in pts])), pts[deepest][2],
                         xs.min() + half_length, xs.max() + half_length, xs.max() - xs.min(), ys.max() - ys.min(),
                         flip * ball_x + half_length))
    cols = ["match_id", "frame", "period", "defending_team_id", "attacking_team_id", "oop_phase", "n_outfield",
            "share_detected", "deepest_detected", "line_height", "front_height", "depth", "width", "ball_height"]
    return pd.DataFrame(rows, columns=cols)


def build_shape(data_dir: Path, cache: Path) -> pd.DataFrame:
    """Defending shape for all matches, cached as a compressed CSV."""
    cache = Path(cache)
    if cache.exists():
        return pd.read_csv(cache)
    check_data(data_dir)
    parts = []
    for mid in match_ids(data_dir):
        print(f"  reading tracking of match {mid}", flush=True)
        parts.append(shape_for_match(data_dir, mid))
    df = pd.concat(parts, ignore_index=True)
    names = team_names(data_dir)
    df["defending_team"] = df["defending_team_id"].map(names)
    df["attacking_team"] = df["attacking_team_id"].map(names)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.round(3).to_csv(cache, index=False)
    return pd.read_csv(cache)
