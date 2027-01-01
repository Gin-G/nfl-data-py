"""Do the published boards' touchdowns imply the right chance of scoring?

Published 2026 boards against what happened. P(any TD) = 1 - exp(-(rushing + receiving
TDs)). Everyone who played an offensive snap counts, with no stat line read as no TD;
players who did not play are dropped, as a sportsbook voids them.

    PYTHONPATH=.:$NP python experiments/anytime_td_calibration.py [first_week last_week]
"""
import sys

import nflreadpy as nfl
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from upside_sheet import load_board  # noqa: E402

SEASON = 2026


def load(first, last):
    ids = nfl.load_rosters([SEASON]).to_pandas()[["gsis_id", "pfr_id"]].dropna().drop_duplicates("pfr_id")
    stats = nfl.load_player_stats([SEASON]).to_pandas()
    stats["td"] = stats.rushing_tds + stats.receiving_tds
    snaps = nfl.load_snap_counts([SEASON]).to_pandas().merge(ids, left_on="pfr_player_id", right_on="pfr_id")
    snaps = snaps[snaps.offense_snaps > 0]
    out = []
    for week in range(first, last + 1):
        board = load_board(SEASON, week)
        board["x"] = board.rushing_tds.fillna(0) + board.receiving_tds.fillna(0)
        now = stats[stats.week == week]
        played = set(snaps[snaps.week == week].gsis_id) | set(now.player_id)
        rows = board[board.player_id.isin(played) & board.position.isin(["RB", "WR", "TE"])]
        rows = rows.merge(now[["player_id", "td"]], on="player_id", how="left").fillna({"td": 0})
        out.append(rows.assign(week=week)[["week", "player_id", "position", "x", "td"]])
    d = pd.concat(out, ignore_index=True)
    return d.assign(p=1 - np.exp(-d.x), hit=(d.td > 0).astype(float))


def gap_ci(d, draws=4000):
    """Actual minus predicted, resampling whole weeks."""
    weeks = d.assign(g=d.hit - d.p).groupby("week").g.agg(["sum", "size"]).to_numpy()
    pick = np.random.default_rng(0).integers(0, len(weeks), (draws, len(weeks)))
    s = weeks[pick].sum(axis=1)
    return np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])


if __name__ == "__main__":
    first, last = (int(a) for a in sys.argv[1:3]) if len(sys.argv) > 2 else (4, 16)
    d = load(first, last)
    bins = pd.cut(d.p, [0, .05, .1, .15, .2, .25, .3, .4, .5, 1])
    print(d.groupby(bins, observed=True).agg(n=("hit", "size"), pred=("p", "mean"), act=("hit", "mean")).round(3))
    top = d[d.p > .1]
    for name, g in [("all", top), *top.groupby("position")]:
        lo, hi = gap_ci(g)
        print(f"{name:4} n={len(g)} pred {g.p.mean():.3f} act {g.hit.mean():.3f} gap {g.hit.mean() - g.p.mean():+.3f} "
              f"[{lo:+.3f}, {hi:+.3f}]  TDs pred {g.x.sum():.0f} act {g.td.sum():.0f}")
