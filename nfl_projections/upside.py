"""Upside spots: what changed this week that a history-based board cannot see.

Context for the lineup chat, deliberately **not** a correction to the board.
The board is a value baseline (EXPERIMENTS.md: its ceiling is ~2.1x its mean
for everyone, so it cannot rank upside, and volatility-widening failed). What
the user's best calls have had in common is a *change* this week: a starter
out, a team's targets freed up, a quarterback change. Those are computable
before kickoff from the injury report and trailing usage, and nothing else.

Every flag is built from:
  * trailing usage - each player's share of his team's targets and carries,
    and a quarterback's attempts, over the team's last ``LOOKBACK`` games of
    the season BEFORE the week (leakage-safe, the week never sees itself);
  * the set of players who will not play (injury report Out/Doubtful, roster
    status, or late news) - passed in, so the same code runs on history and
    on a live week.

Flags (column, meaning):
  ``steps_up``      teammates at his position, with more usage than him, are out
  ``next_up``       he is the healthy player with the most usage at his position
                    on a team whose usage leader is out (the promoted starter)
  ``vacated_tgt``   share of the team's targets that belonged to out players
  ``vacated_car``   same for carries
  ``qb1_out``       the team's attempts leader is out (a quarterback change)
  ``volume_td_gap`` from ``opportunity``: volume-implied points minus scored -
                    the one opportunity term with a measured, if small, edge

Nothing here names a player: tests rename every player and require identical
flags. Matchup, weather, game totals and ownership are carried by the sheet as
display columns only and never enter a flag.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .opportunity import _volume

POSITIONS = ("QB", "RB", "WR", "TE")
LOOKBACK = 4                 # team games of trailing usage
MIN_GAMES = 2                # a player needs this many to have a usage line
# Display thresholds, chosen before the backtest and then checked by it
# (experiments/upside_flags_backtest.py), not fitted to it.
VACATED_TGT_MIN = 0.15       # a sixth of the passing game freed up
CATCHER_TGT_MIN = 0.10       # ...going to someone who already gets targets
TD_GAP_MIN = 3.0             # 3+ points/game of volume not yet scored


def usage(weekly: pd.DataFrame, season: int, week: int, *,
          lookback: int = LOOKBACK) -> pd.DataFrame:
    """Per-player trailing usage from the team's last `lookback` games before `week`."""
    d = _volume(weekly)
    d = d[(d.season == int(season)) & (d.week < int(week)) & d.position.isin(POSITIONS)]
    if d.empty:
        return pd.DataFrame(columns=["player_id", "team", "position", "games",
                                     "tgt_share", "car_share", "att_pg", "use"])
    # The team's last N game weeks (byes skipped), per team.
    tw = d[["_team", "week"]].drop_duplicates().sort_values("week")
    tw = tw.groupby("_team").tail(lookback)
    d = d.merge(tw, on=["_team", "week"])
    skill = d[d.position != "QB"]
    team = skill.groupby("_team").agg(t_tgt=("targets", "sum"), t_car=("carries", "sum"))
    team_games = tw.groupby("_team").week.nunique().rename("t_games")
    g = d.groupby(["player_id", "_team"]).agg(
        position=("position", "last"), games=("week", "nunique"),
        tgt=("targets", "sum"), car=("carries", "sum"), att=("attempts", "sum"),
        name=("player_display_name", "last")).reset_index()
    g = g.join(team, on="_team").join(team_games, on="_team")
    g["tgt_share"] = g.tgt / g.t_tgt.replace(0, np.nan)
    g["car_share"] = g.car / g.t_car.replace(0, np.nan)
    g["att_pg"] = g.att / g.games
    # One usage number to rank a position room by: attempts for a QB, the
    # player's share of the team's opportunities for everyone else, averaged
    # over the TEAM's games so a player who missed two of four ranks lower.
    opp = g.tgt + g.car
    t_opp = (g.t_tgt + g.t_car).replace(0, np.nan)
    g["use"] = np.where(g.position == "QB", g.att / g.t_games, opp / t_opp)
    g = g[g.games >= MIN_GAMES]
    return g.rename(columns={"_team": "team"})[
        ["player_id", "name", "team", "position", "games", "tgt_share", "car_share",
         "att_pg", "use"]].reset_index(drop=True)


def flags(use: pd.DataFrame, out_ids) -> pd.DataFrame:
    """Flags for every player in `use` who is NOT out. `out_ids`: gsis ids."""
    out_ids = set(out_ids or ())
    u = use.copy()
    u["is_out"] = u.player_id.isin(out_ids)
    rows = []
    for team, t in u.groupby("team"):
        gone = t[t.is_out]
        v_tgt = float(gone[gone.position != "QB"].tgt_share.fillna(0).sum())
        v_car = float(gone[gone.position != "QB"].car_share.fillna(0).sum())
        qbs = t[t.position == "QB"].sort_values("use", ascending=False)
        qb1_out = bool(len(qbs) and qbs.iloc[0].is_out)
        for pos, room in t.groupby("position"):
            room = room.sort_values("use", ascending=False)
            leader_out = bool(room.iloc[0].is_out)
            healthy = room[~room.is_out]
            top_healthy = healthy.player_id.iloc[0] if len(healthy) else None
            for _, r in healthy.iterrows():
                above = room[(room.use > r.use) & room.is_out]
                rows.append({
                    "player_id": r.player_id, "team": team, "position": pos,
                    "steps_up": int(len(above)),
                    "next_up": bool(leader_out and r.player_id == top_healthy),
                    "vacated_tgt": v_tgt, "vacated_car": v_car, "qb1_out": qb1_out,
                    "tgt_share": r.tgt_share, "car_share": r.car_share, "use": r.use,
                })
    cols = ["player_id", "team", "position", "steps_up", "next_up", "vacated_tgt",
            "vacated_car", "qb1_out", "tgt_share", "car_share", "use"]
    return pd.DataFrame(rows, columns=cols)


# What the backtest found (experiments/upside_flags_backtest.py, production
# board 2025 wk3-18 + 2026 wk3-14, 5,235 player-weeks projected >= 4; boom =
# actual >= 1.5x board and +6; lift is over players projected the same):
#
#   next_up        UPSIDE  boom +4.6% Friday out-set [-1.9, +11.9],
#                          +7.7% with game-day inactives [+1.3, +14.6]; fewer busts
#   volume_td_gap  LEAN UP boom +3.3% [-1.2, +7.5]; busts 16% vs 22% expected
#   steps_up       INFO    a non-leader moving up a slot: nothing either way
#   vacated_tgt    INFO    nothing overall; 2026 alone was negative
#   qb1_out (WR/TE) FADE   boom -8.0% [-11.2, -4.5]; positive in 1 week of 5
#
# So the sheet sorts the two upside flags first, prints the QB change as a
# caution, and shows the rest as plain information.
UPSIDE, LEAN, INFO, FADE = "upside", "lean up", "info", "caution"


def _true(x) -> bool:
    """A flag cell is set only when it is literally true. Rows joined from the
    board with no usage line carry NaN, and NaN is truthy in Python."""
    return x is True or x is np.True_ or (isinstance(x, (int, float)) and pd.notna(x) and x == 1)


def notes(r) -> list:
    """[(kind, text)] for one row, kinds as above."""
    n = []
    if _true(r.get("next_up")):
        n.append((UPSIDE, "starter out: next up"))
    elif pd.notna(r.get("steps_up")) and r.get("steps_up", 0) > 0:
        n.append((INFO, f"{int(r['steps_up'])} ahead of him out"))
    gap = r.get("volume_td_gap")
    if gap is not None and pd.notna(gap) and gap >= TD_GAP_MIN:
        n.append((LEAN, f"TD-due +{gap:.1f}/g"))
    tgt = r.get("tgt_share")
    catcher = (r.get("position") in ("WR", "TE", "RB") and tgt is not None
               and pd.notna(tgt) and tgt >= CATCHER_TGT_MIN)
    vac = r.get("vacated_tgt")
    if catcher and vac is not None and pd.notna(vac) and vac >= VACATED_TGT_MIN:
        n.append((INFO, f"{r['vacated_tgt']:.0%} of team targets out"))
    if r.get("position") in ("WR", "TE") and _true(r.get("qb1_out")):
        n.append((FADE, "QB change (receivers usually drop)"))
    return n


def labels(f: pd.DataFrame) -> pd.Series:
    """Readable notes per row, upside first."""
    order = {UPSIDE: 0, LEAN: 1, FADE: 2, INFO: 3}
    out = []
    for _, r in f.iterrows():
        n = sorted(notes(r), key=lambda kv: order[kv[0]])
        out.append("; ".join(f"[{k}] {t}" for k, t in n))
    return pd.Series(out, index=f.index, dtype=object)


def upside_score(f: pd.DataFrame) -> pd.Series:
    """Sort key only (2 = upside, 1 = lean up, 0 = none, -1 = caution).
    Never a projection adjustment."""
    def one(r):
        kinds = {k for k, _ in notes(r)}
        if UPSIDE in kinds:
            return 2
        if LEAN in kinds:
            return 1
        if FADE in kinds:
            return -1
        return 0
    return pd.Series([one(r) for _, r in f.iterrows()], index=f.index, dtype=int)
