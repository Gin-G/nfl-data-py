"""Two live-board checks on 2026, read-only (public /projections/ + nflverse).

1. Promoted RB2s. The team's RB1 (most carries+targets over his prior 3 games)
   is absent; the next back by the same trailing usage is the promoted one.
   Two kinds of absence, kept apart:
     friday  - RB1 carried report_status Out on the final report (the board knew)
     gameday - RB1 had no stat line but was not Out on Friday (the board could
               not know; Sunday inactives and late scratches)
   Compared with every other RB the same weeks, matched on board level.

2. Last-game spikes ("hot streak"). spike = last game's FD points minus the
   player's mean over his earlier 2026 games (>= 3 of them). Slope of the
   board's error (actual - projected) on spike per position, bootstrap CI, and
   the top-decile spike group's mean error.

Published boards are the latest run per week; rows computed after the team's
gameday are excluded, as in live_week_accuracy.py.

    python experiments/live_promotion_and_spike.py 2026 14
"""
import json
import sys
import urllib.request
import warnings

import numpy as np
import pandas as pd
import nflreadpy as nfl

from nfl_projections.scoring import fanduel_points_from_stats

warnings.filterwarnings("ignore")
API = "https://nfl-api.nickknows.net/projections/"
RNG = np.random.default_rng(0)


def board(season, week):
    req = urllib.request.Request(f"{API}?season={season}&week={week}&limit=2000",
                                 headers={"User-Agent": "Mozilla/5.0"})
    d = pd.DataFrame(json.load(urllib.request.urlopen(req))["data"])
    d["week"] = week
    return d


def boot_mean(x, n=4000):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    m = RNG.choice(x, (n, len(x))).mean(1)
    return np.percentile(m, 2.5), np.percentile(m, 97.5)


def boot_slope(x, y, n=4000):
    x, y = np.asarray(x, float), np.asarray(y, float)
    idx = RNG.integers(0, len(x), (n, len(x)))
    s = [np.polyfit(x[i], y[i], 1)[0] for i in idx]
    return np.polyfit(x, y, 1)[0], np.percentile(s, 2.5), np.percentile(s, 97.5)


def main(season, last_week):
    st = nfl.load_player_stats([season]).to_pandas()
    st = st[st.season_type == "REG"].copy()
    st["fp"] = fanduel_points_from_stats(st)
    st["touch"] = st.carries.fillna(0) + st.targets.fillna(0)
    inj = nfl.load_injuries([season]).to_pandas()
    out = set(zip(inj[inj.report_status == "Out"].gsis_id, inj[inj.report_status == "Out"].week))
    sch = nfl.load_schedules([season]).to_pandas()
    sch = sch[sch.game_type == "REG"]

    boards = []
    for w in range(2, last_week + 1):
        b = board(season, w)
        s = sch[sch.week == w]
        day = {**dict(zip(s.home_team, s.gameday)), **dict(zip(s.away_team, s.gameday))}
        b = b[~(pd.to_datetime(b.computed_at).dt.date.astype(str) > b.team.map(day))]
        boards.append(b)
    B = pd.concat(boards, ignore_index=True)
    act = st.set_index(["player_id", "week"]).fp.rename("actual")
    B = B.join(act, on=["player_id", "week"])
    B["err"] = B.actual - B.projected_points

    # ---- 1. promoted RB2s
    rb = st[st.position == "RB"].sort_values(["player_id", "week"])
    rows = []
    for w in range(2, last_week + 1):
        prior = rb[(rb.week < w) & (rb.week >= w - 3)]
        usage = prior.groupby(["team", "player_id"]).touch.mean().reset_index()
        played_w = set(rb[rb.week == w].player_id)
        for team, g in usage.groupby("team"):
            g = g.sort_values("touch", ascending=False)
            if len(g) < 2:
                continue
            rb1, rb2 = g.iloc[0].player_id, g.iloc[1].player_id
            if rb1 in played_w:
                continue
            if not (sch[(sch.week == w) & ((sch.home_team == team) | (sch.away_team == team))]).shape[0]:
                continue  # bye
            kind = "friday" if (rb1, w) in out else "gameday"
            rows.append(dict(week=w, team=team, rb1=rb1, player_id=rb2, kind=kind))
    P = pd.DataFrame(rows).merge(B[["player_id", "week", "player_name", "projected_points", "actual", "err"]],
                                 on=["player_id", "week"], how="left")
    P = P[P.actual.notna() & P.projected_points.notna()]
    names = st.drop_duplicates("player_id").set_index("player_id").player_display_name
    P["rb1_name"] = P.rb1.map(names)
    pd.set_option("display.width", 200)
    print("=== promoted RB2s (RB1 absent; played; on the board before kickoff)")
    print(P[["week", "team", "kind", "rb1_name", "player_name", "projected_points", "actual", "err"]]
          .round(1).sort_values(["kind", "week"]).to_string(index=False))
    others = B[(B.position == "RB") & B.actual.notna() & ~B.set_index(["player_id", "week"]).index.isin(
        list(zip(P.player_id, P.week)))]
    for kind in ["friday", "gameday", "all"]:
        d = P if kind == "all" else P[P.kind == kind]
        if d.empty:
            continue
        lo, hi = boot_mean(d.err)
        # level-matched control: other RBs whose board sits in the same range
        ctrl = others[others.projected_points.between(d.projected_points.min(), d.projected_points.max())]
        clo, chi = boot_mean(ctrl.err)
        print(f"{kind:8} n={len(d):3} board {d.projected_points.mean():5.1f} actual {d.actual.mean():5.1f} "
              f"err {d.err.mean():+5.2f} [{lo:+.2f},{hi:+.2f}] | other RBs same board range n={len(ctrl)} "
              f"err {ctrl.err.mean():+5.2f} [{clo:+.2f},{chi:+.2f}]")

    # ---- 2. last-game spike
    st = st.sort_values(["player_id", "week"])
    g = st.groupby("player_id")
    st["last_fp"] = g.fp.shift(1)
    st["prior_mean"] = g.fp.transform(lambda s: s.shift(2).expanding().mean())
    st["n_prior"] = g.fp.cumcount() - 1
    st["spike"] = st.last_fp - st.prior_mean
    S = B.merge(st[["player_id", "week", "spike", "n_prior"]], on=["player_id", "week"], how="inner")
    S = S[S.actual.notna() & S.spike.notna() & (S.n_prior >= 3) & S.position.isin(["QB", "RB", "WR", "TE"])]
    print("\n=== board error vs last-game spike (err = actual - board; negative slope = board chases spikes)")
    for pos in ["QB", "RB", "WR", "TE"]:
        d = S[S.position == pos]
        b, lo, hi = boot_slope(d.spike, d.err)
        q = d.spike.quantile(0.9)
        top = d[d.spike >= q]
        tlo, thi = boot_mean(top.err)
        print(f"{pos} n={len(d):4} slope {b:+.3f} [{lo:+.3f},{hi:+.3f}] | top-decile spike (>= {q:4.1f}) "
              f"n={len(top):3} err {top.err.mean():+5.2f} [{tlo:+.2f},{thi:+.2f}] vs all {d.err.mean():+5.2f}")
    return P, S


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
