"""Where the board and a hand-exported expert projection disagree most, and why.

The experts are a second opinion for finding our mistakes. Nothing here changes
a projection, feeds the optimizer or goes to a server: the file is read from
disk, its terms are personal use only, and this repo is public, so neither it
nor this script's output belongs in git.

    python scripts/outliers.py 2026 17 ~/Downloads/fantasyguru-...csv
    python scripts/outliers.py 2026 17 --grade        # after the games

Our numbers run lower than theirs, so each position is first moved to a common
level; what is left is who, not how much. The first run saves both sides to
~/.local/share/nfl-outliers/, which is what --grade scores.

The "why" column is only what public data shows: recent work, starts, and
teammates out. An empty one means a difference of opinion, or theirs is wrong.
"""
import argparse
import pathlib
import sys
import warnings

import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from nfl_projections import starters  # noqa: E402
from nfl_projections.scoring import fanduel_points_from_stats  # noqa: E402
from nfl_projections.utils import normalize_player_name  # noqa: E402
from upside_sheet import load_board  # noqa: E402

warnings.filterwarnings("ignore")
OUT_DIR = pathlib.Path.home() / ".local/share/nfl-outliers"
STATS = ("https://github.com/nflverse/nflverse-data/releases/download/stats_player/"
         "stats_player_week_{}.parquet")
TEAMS = {"LAR": "LA", "JAC": "JAX", "WSH": "WAS", "ARZ": "ARI", "BLT": "BAL", "CLV": "CLE", "HST": "HOU"}
MIN_POINTS = 5.0


def load_experts(path):
    d = pd.read_csv(path, encoding="utf-8-sig")
    d.columns = [c.strip().lower() for c in d.columns]
    d = d.rename(columns={"proj": "theirs", "own %": "own", "pos": "position"})
    missing = {"player", "team", "position", "theirs"} - set(d.columns)
    if missing:
        raise SystemExit(f"not a projections export, no column for: {', '.join(sorted(missing))}")
    d["theirs"] = pd.to_numeric(d.theirs, errors="coerce")
    d["team"] = d.team.replace(TEAMS)
    d["key"] = d.player.map(normalize_player_name)
    return d[d.theirs.notna()].drop_duplicates(["key", "team", "position"])


def compare(board, experts):
    """Both sides on one level per position, biggest disagreement first."""
    b = board.assign(key=board.player_name.map(normalize_player_name))
    m = experts.merge(b[["key", "team", "position", "player_id", "projected_points", "depth_rank",
                         "prediction_type", "computed_at"]], on=["key", "team", "position"], how="inner")
    m = m[(m.theirs >= MIN_POINTS) | (m.projected_points >= MIN_POINTS)].copy()
    by = m.groupby("position")
    m["ours"] = m.projected_points + by.theirs.transform("median") - by.projected_points.transform("median")
    m["gap"] = m.theirs - m.ours
    return m.sort_values("gap", key=abs, ascending=False)


def season_stats(season):
    s = pd.concat([pd.read_parquet(STATS.format(y)) for y in (season - 1, season)])
    s = s[s.season_type == "REG"].copy()
    s["fp"] = fanduel_points_from_stats(s)
    for c in ("attempts", "carries", "targets"):
        s[c] = pd.to_numeric(s[c], errors="coerce").fillna(0.0)
    return s


def why(row, stats, season, week, out):
    g = stats[(stats.player_id == row.player_id)
              & ((stats.season < season) | (stats.week < week))].sort_values(["season", "week"])
    notes = []
    now = g[g.season == season].tail(6)
    if row.position == "QB":
        n = starters.recent_starts(g)
        if n < starters.WINDOW:
            notes.append(f"started {n} of his last {starters.WINDOW}")
        work = now.attempts + now.carries
    else:
        work = now.carries + now.targets
    if len(now) >= 4 and row.position != "QB":
        new, old = work.tail(2).mean(), work.iloc[:-2].mean()
        if new >= 1.5 * old and new - old >= 4 or old >= 1.5 * new and old - new >= 4:
            notes.append(f"touches+targets {old:.0f} -> {new:.0f} in the last two")
    if len(now):
        notes.append("last: " + " ".join(f"{p:.0f}" for p in now.fp.tail(4)))
    gone = [n for n in out.get((row.team, row.position), []) if n != row.player]
    if gone:
        notes.append("out: " + ", ".join(gone[:3]))
    return "; ".join(notes)


def show(d):
    pd.set_option("display.width", 220, "display.max_colwidth", 90)
    cols = [c for c in ("player", "team", "position", "salary", "own", "theirs", "projected_points", "gap", "why")
            if c in d]
    print(d[cols].rename(columns={"projected_points": "board"}).round(1).to_string(index=False))


def grade(path, season, week):
    d = pd.read_csv(path)
    s = season_stats(season)
    s = s[(s.season == season) & (s.week == week)]
    d = d.merge(s[["player_id", "fp"]], on="player_id", how="inner")
    if d.empty:
        raise SystemExit(f"no week {week} results published yet")
    d["closer"] = (d.theirs - d.fp).abs() < (d.ours - d.fp).abs()
    print(f"{len(d)} players. Order against the result: ours {d.ours.corr(d.fp, method='spearman'):.3f}, "
          f"theirs {d.theirs.corr(d.fp, method='spearman'):.3f}")
    big = d[d.gap.abs() >= 3]
    print(f"Disagreements of 3+ points: they were closer on {int(big.closer.sum())} of {len(big)}")
    print(big[["player", "team", "position", "theirs", "ours", "fp", "closer"]].round(1).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("season", type=int)
    ap.add_argument("week", type=int)
    ap.add_argument("csv", nargs="?")
    ap.add_argument("--grade", action="store_true")
    ap.add_argument("--top", type=int, default=20)
    a = ap.parse_args()
    saved = OUT_DIR / f"{a.season}_w{a.week}.csv"
    if a.grade:
        return grade(saved, a.season, a.week)
    if not a.csv:
        ap.error("give the exported file, or --grade")
    board = load_board(a.season, a.week)
    d = compare(board, load_experts(a.csv))
    off = board[board.prediction_type == "injured_out"]
    out = off.groupby(["team", "position"]).player_name.apply(list).to_dict()
    stats = season_stats(a.season)
    d["why"] = [why(r, stats, a.season, a.week, out) for r in d.itertuples()]
    print(f"{len(d)} players on both sides; each position moved to a common level first\n")
    print("THEY ARE HIGHER"); show(d[d.gap > 0].head(a.top))
    print("\nWE ARE HIGHER"); show(d[d.gap < 0].head(a.top))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    d.to_csv(saved, index=False)
    print(f"\nsaved {saved}")


if __name__ == "__main__":
    main()
