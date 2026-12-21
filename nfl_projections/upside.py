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


# --- Opportunity view ------------------------------------------------------
# The user's first read is opportunity: targets and carries, not the box score
# they produced. These columns show the trailing share, split by who was
# throwing, and flag a returning teammate who blurs a backfield. All display:
# none of it enters a flag, a score or a projection.
SHARE_WEEKS = 3              # the team's last N games for the recent line
LOW_N = 3                    # fewer games with this QB than this = low sample
RETURN_MAX_RECENT = 1        # played at most this many of the recent games...
RETURN_MIN_GAMES = 2         # ...but this many this season, at...
RETURN_CAR_SHARE = 0.30      # ...this carry share (RB) or
RETURN_TGT_SHARE = 0.15      # ...this target share (WR/TE) when active
MATE_MIN_SHARE = 0.10        # a teammate counts in the room at this opp share
SPLIT_MIN_DIFF = 3.0         # show a with/without split this many opp/game apart

SHARE_COLS = ["player_id", "qb_now", "recent_tgts", "tgt_pg_l3", "tgt_sh_l3",
              "car_sh_l3", "qb_games", "tgt_pg_qb", "tgt_sh_qb", "car_sh_qb",
              "qb_low_n", "stint_games", "tgt_pg_stint", "returning", "returning_sh",
              "sh_with_ret", "split_mate", "opp_pg_with", "n_with",
              "opp_pg_without", "n_without"]


def share_view(weekly: pd.DataFrame, season: int, week: int, out_ids=(), *,
               weeks: int = SHARE_WEEKS) -> pd.DataFrame:
    """Per skill player: recent targets and shares, the same split to games
    thrown by the QB expected to start this week, and any returning teammate.

    The QB of record for a team-week is that week's attempts leader. The QB
    expected this week is the most recent QB of record who is not out."""
    out_ids = set(out_ids or ())
    d = _volume(weekly)
    d = d[(d.season == int(season)) & (d.week < int(week)) & d.position.isin(POSITIONS)]
    if d.empty:
        return pd.DataFrame(columns=SHARE_COLS)
    qbs = (d[d.position == "QB"].sort_values(["attempts", "player_id"])
           .groupby(["_team", "week"]).tail(1))
    rec = qbs.set_index(["_team", "week"])
    d = d.join(rec.player_id.rename("qb_id"), on=["_team", "week"])
    qb_now, stint = {}, {}
    for team, g in qbs.sort_values("week", ascending=False).groupby("_team", sort=False):
        live = g[~g.player_id.isin(out_ids)]
        if len(live):
            qid = live.player_id.iloc[0]
            qb_now[team] = (qid, live.player_display_name.iloc[0])
            # the current stint: his consecutive team games as QB of record,
            # counting back from the most recent one he started
            run = []
            for pid_, wk in zip(g.player_id, g.week):
                if wk > live.week.iloc[0]:
                    continue
                if pid_ != qid:
                    break
                run.append(wk)
            stint[team] = set(run)

    skill = d[d.position != "QB"].copy()
    tw = skill.groupby(["_team", "week"]).agg(t_tgt=("targets", "sum"),
                                              t_car=("carries", "sum"))
    skill = skill.join(tw, on=["_team", "week"])
    recent = (tw.reset_index()[["_team", "week"]].sort_values("week")
              .groupby("_team").tail(weeks))
    recent_set = set(zip(recent._team, recent.week))
    skill["recent"] = [k in recent_set for k in zip(skill._team, skill.week)]

    def shares(g):
        tt, tc = g.t_tgt.sum(), g.t_car.sum()
        n = g.week.nunique()
        return (g.targets.sum() / n if n else np.nan,
                g.targets.sum() / tt if tt else np.nan,
                g.carries.sum() / tc if tc else np.nan)

    # active-season share per player, for spotting a returning teammate
    act = pd.DataFrame(
        [{"player_id": pid, "_team": team, "position": pos,
          "n_recent": int(g.recent.sum()), "n_all": g.week.nunique(),
          "sh_tgt": shares(g)[1], "sh_car": shares(g)[2],
          "name": g.sort_values("week").player_display_name.iloc[-1],
          "weeks": frozenset(g.week)}
         for (pid, team, pos), g in skill.groupby(["player_id", "_team", "position"])],
        columns=["player_id", "_team", "position", "n_recent", "n_all", "sh_tgt",
                 "sh_car", "name", "weeks"])
    ret = act[~act.player_id.isin(out_ids) & (act.n_recent <= RETURN_MAX_RECENT)
              & (act.n_all >= RETURN_MIN_GAMES)
              & np.where(act.position == "RB", act.sh_car >= RETURN_CAR_SHARE,
                         act.sh_tgt >= RETURN_TGT_SHARE)]

    rows = []
    for (pid, team, pos), g in skill.groupby(["player_id", "_team", "position"]):
        g = g.sort_values("week")
        r = g[g.recent]
        if r.empty:
            continue
        by_wk = dict(zip(r.week, r.targets.astype(int)))
        rtgt = "/".join(str(by_wk.get(w, "-"))
                        for w in sorted(recent[recent._team == team].week))
        t_pg, t_sh, c_sh = shares(r)
        qid, qname = qb_now.get(team, (None, None))
        q = g[g.qb_id == qid] if qid else g.iloc[0:0]
        q_pg, q_sh, q_csh = shares(q) if len(q) else (np.nan,) * 3
        st = g[g.week.isin(stint.get(team, set()))]
        s_pg = shares(st)[0] if len(st) else np.nan
        split = _room_split(g, act, team, pos, pid, recent_set, out_ids)
        mates = ret[(ret._team == team) & (ret.position == pos) & (ret.player_id != pid)]
        if len(mates):
            m = mates.sort_values("sh_car" if pos == "RB" else "sh_tgt").iloc[-1]
            m_sh = m.sh_car if pos == "RB" else m.sh_tgt
            together = g[g.week.isin(m.weeks)]
            own = shares(together)[2 if pos == "RB" else 1] if len(together) else np.nan
            ret_name = m["name"]
        else:
            m_sh = own = np.nan
            ret_name = None
        rows.append({"player_id": pid, "qb_now": qname, "recent_tgts": rtgt,
                     "tgt_pg_l3": t_pg, "tgt_sh_l3": t_sh, "car_sh_l3": c_sh,
                     "qb_games": int(q.week.nunique()), "tgt_pg_qb": q_pg,
                     "tgt_sh_qb": q_sh, "car_sh_qb": q_csh,
                     "qb_low_n": bool(qid) and st.week.nunique() < LOW_N,
                     "stint_games": int(st.week.nunique()), "tgt_pg_stint": s_pg,
                     **split,
                     "returning": ret_name, "returning_sh": m_sh,
                     "sh_with_ret": own})
    out = pd.DataFrame(rows, columns=SHARE_COLS)
    for c in ("qb_now", "recent_tgts", "returning", "split_mate"):
        out[c] = pd.Series(out[c].tolist(), index=out.index, dtype=object)
    return out


def _room_split(g, act, team, pos, pid, recent_set, out_ids) -> dict:
    """The healthy same-position teammate whose presence moves this player's
    opportunities (carries + targets per game) the most, with and without him.
    He must be in the room now: active in the recent window or back from an
    absence, at MATE_MIN_SHARE of the team's opportunities when active."""
    none = {"split_mate": None, "opp_pg_with": np.nan, "n_with": 0,
            "opp_pg_without": np.nan, "n_without": 0}
    mates = act[(act._team == team) & (act.position == pos) & (act.player_id != pid)
                & ~act.player_id.isin(out_ids)
                & (np.maximum(act.sh_tgt.fillna(0), act.sh_car.fillna(0)) >= MATE_MIN_SHARE)]
    opp = g.targets + g.carries
    best, best_diff = none, 0.0
    for _, m in mates.iterrows():
        with_ = g.week.isin(m.weeks)
        if with_.sum() < 1 or (~with_).sum() < 2:
            continue
        a, b = float(opp[with_].mean()), float(opp[~with_].mean())
        if abs(a - b) > best_diff:
            best_diff = abs(a - b)
            best = {"split_mate": m["name"], "opp_pg_with": a, "n_with": int(with_.sum()),
                    "opp_pg_without": b, "n_without": int((~with_).sum())}
    return best if best_diff >= SPLIT_MIN_DIFF else none


def opportunity_note(r) -> str:
    """One readable cell: recent targets, the split with this week's QB, and a
    returning teammate. Display only."""
    if not isinstance(r.get("recent_tgts"), str):
        return ""
    bits = []
    if r.get("position") == "RB" and pd.notna(r.get("car_sh_l3")):
        bits.append(f"car {r['car_sh_l3']:.0%}")
    bits.append(f"tgt {r['recent_tgts']}")
    if _true(r.get("next_up")):
        vac = [f"{r[c]:.0%} of team {k} open" for c, k in
               (("vacated_car", "carries"), ("vacated_tgt", "targets"))
               if pd.notna(r.get(c)) and r.get(c) >= 0.10]
        bits.extend(vac)
    qb = r.get("qb_now")
    if isinstance(qb, str) and pd.notna(r.get("tgt_pg_stint")):
        low = " LOW n" if _true(r.get("qb_low_n")) else ""
        last = qb.split()[-1]
        txt = f"{r['tgt_pg_stint']:.1f} tgt/g w/ {last} this stint (n={int(r['stint_games'])}{low}"
        if r.get("qb_games", 0) > r.get("stint_games", 0) and pd.notna(r.get("tgt_pg_qb")):
            txt += f"; {r['tgt_pg_qb']:.1f} over all {int(r['qb_games'])}"
        bits.append(txt + ")")
    if isinstance(r.get("returning"), str):
        kind = "car" if r.get("position") == "RB" else "tgt"
        own = r.get("sh_with_ret")
        with_ = f", his {kind} {own:.0%} with him" if pd.notna(own) else ""
        bits.append(f"RETURNING? {r['returning']} ({kind} {r['returning_sh']:.0%}{with_})")
    if isinstance(r.get("split_mate"), str):
        bits.append(f"opp/g with {r['split_mate']} {r['opp_pg_with']:.1f} (n={int(r['n_with'])})"
                    f" vs without {r['opp_pg_without']:.1f} (n={int(r['n_without'])})")
    return "; ".join(bits)
