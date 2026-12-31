"""What do the experts know about a back's role that the board does not?

external_consensus.py found the consensus orders players better than the
published 2026 board, mostly backs. This builds a deliberately simple
projection from public usage alone (fading shares of the team's work, divided
among whoever is available on Friday), fits it on 2021-25 and scores it on
2026, next to the board and the consensus, on the same players.

Availability is the Friday report (Out or Doubtful) plus roster status, except
"inactive", which is only announced on game day.

    python experiments/usage_board.py
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import external_consensus as x
from nfl_projections.scoring import fanduel_points_from_stats

REL = "https://github.com/nflverse/nflverse-data/releases/download/"
GROUPS = {"RB": ["RB", "FB", "HB"], "WR": ["WR"], "TE": ["TE"]}
HALF = (1, 3, 8)


def games():
    s = pd.concat([x.cached(f"stats_player_week_{y}.parquet", x.STATS.format(y)) for y in range(2019, 2027)])
    s = s[(s.season_type == "REG")].copy()
    s["fp"] = fanduel_points_from_stats(s)
    for c in ("carries", "targets"):
        s[c] = s[c].fillna(0.0)
        s[f"{c}_team"] = s.groupby(["season", "week", "team"])[c].transform("sum")
    s["car_share"], s["tgt_share"] = s.carries / s.carries_team.clip(lower=1), s.targets / s.targets_team.clip(lower=1)
    # What the touches are worth to an average player: a target is worth about twice a carry.
    s["work"] = 0.62 * s.carries + 1.35 * s.targets
    s["work_team"] = s.groupby(["season", "week", "team"]).work.transform("sum")
    return s[["player_id", "season", "week", "team", "fp", "car_share", "tgt_share", "work", "work_team"]]


def pool():
    """Everyone on a roster each week, with Friday availability."""
    r = pd.concat([x.cached(f"rosterw_{y}.parquet", f"{REL}weekly_rosters/roster_weekly_{y}.parquet",
                            columns=["season", "week", "team", "position", "gsis_id", "status", "game_type"])
                   for y in range(2020, 2027)])
    r = r[(r.game_type == "REG") & r.gsis_id.notna()].rename(columns={"gsis_id": "player_id"})
    r = r.drop_duplicates(["season", "week", "player_id"])
    i = pd.concat([x.cached(f"injuries_{y}.parquet", f"{REL}injuries/injuries_{y}.parquet",
                            columns=["season", "week", "gsis_id", "report_status"]) for y in range(2020, 2027)])
    out = i[i.report_status.isin(["Out", "Doubtful"])][["season", "week", "gsis_id"]].drop_duplicates()
    r = r.merge(out.rename(columns={"gsis_id": "player_id"}).assign(ruled_out=1), how="left",
                on=["season", "week", "player_id"])
    r["avail"] = r.status.isin(["ACT", "INA"]) & r.ruled_out.isna()
    return r


def features():
    s = games().sort_values(["player_id", "season", "week"])
    r = pool()
    r["group"] = r.position.map({p: g for g, ps in GROUPS.items() for p in ps})
    r = r[r.group.notna()].copy()
    # State after each game, then carried to the next roster week.
    keep = ["player_id", "season", "week"]
    g = s.groupby("player_id")
    cols = []
    for c in ("fp", "car_share", "tgt_share", "work"):
        for h in HALF:
            s[f"{c}_{h}"] = g[c].transform(lambda v, h=h: v.ewm(halflife=h).mean())
            cols.append(f"{c}_{h}")
    s["n"] = g.cumcount() + 1
    s["t"] = s.season * 100 + s.week
    r["t"] = r.season * 100 + r.week
    r["t_before"] = r.t - 1
    r = pd.merge_asof(r.sort_values("t_before"), s[["player_id", "t", "n", *cols]].rename(columns={"t": "t_last"})
                      .sort_values("t_last"), left_on="t_before", right_on="t_last", by="player_id")
    r["stale"] = np.where(r.t_last.isna(), 9, np.where(r.t_last // 100 == r.season, r.t - r.t_last, 5))
    r[["n", *cols]] = r[["n", *cols]].fillna(0.0)
    k = ["season", "week", "team", "group"]
    for h in HALF:
        w = r[f"work_{h}"].where(r.avail, 0.0)
        tot = w.groupby([r[c] for c in k]).transform("sum")
        r[f"room_share_{h}"] = w / tot.clip(lower=1)
        r[f"rank_{h}"] = w.groupby([r[c] for c in k]).rank(ascending=False, method="first")
        r[f"rivals_{h}"] = tot - w
        gone = r[f"work_{h}"].where(~r.avail & (r.stale <= 3), 0.0)
        r[f"gone_{h}"] = gone.groupby([r[c] for c in k]).transform("sum")
    tw = s.drop_duplicates(["season", "week", "team"]).sort_values("t")[["team", "t", "work_team"]].copy()
    tw["team_work"] = tw.groupby("team").work_team.transform(lambda v: v.ewm(halflife=5).mean())
    r = pd.merge_asof(r.sort_values("t_before"), tw[["team", "t", "team_work"]].rename(columns={"t": "tt"})
                      .sort_values("tt"), left_on="t_before", right_on="tt", by="team")
    r["fair"] = r.room_share_3 * (r.rivals_3 + r.work_3)
    return r, cols


SETS = {
    "own scoring": ["fp_1", "fp_3", "fp_8"],
    "+ own usage": ["work_1", "work_3", "work_8", "car_share_3", "tgt_share_3", "tgt_share_8", "n", "stale"],
    "+ who is available": [f"{a}_{h}" for a in ("room_share", "rank", "rivals", "gone") for h in HALF] + ["team_work"],
}


def main():
    r, _ = features()
    d = x.matched()
    s = games()[["player_id", "season", "week", "fp"]]
    r = r.drop(columns=["fp"], errors="ignore").merge(s, on=["player_id", "season", "week"])
    for pos in GROUPS:
        fit = r[(r.group == pos) & r.season.between(2021, 2025) & r.avail]
        live = d[(d.position == pos) & (d.season == 2026)].merge(
            r.drop(columns=["fp", "team", "position"]), on=["player_id", "season", "week"])
        # Weight training toward the players anybody would start.
        w = 0.2 + (fit.work_3 > 4)
        used, est = [], {"board": live.ours, "consensus": -np.log(live.fp_rank)}
        for name, extra in SETS.items():
            used = used + extra
            est[f"ridge {name}"] = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 9))).fit(
                fit[used], fit.fp, ridgecv__sample_weight=w).predict(live[used])
        trees = [HistGradientBoostingRegressor(max_iter=150, learning_rate=0.04, max_leaf_nodes=12, min_samples_leaf=60,
                                               l2_regularization=5, random_state=k).fit(fit[used], fit.fp, sample_weight=w)
                 .predict(live[used]) for k in range(3)]
        est["trees, all"] = np.mean(trees, 0)
        z = lambda v: (np.asarray(v) - np.mean(v)) / np.std(v)
        est["board + trees"] = z(est["board"]) + z(est["trees, all"])
        est["board + ridge"] = z(est["board"]) + z(est["ridge + who is available"])
        print(f"\n=== {pos} 2026: {len(live)} player-weeks; trained on {len(fit)}")
        rho = {k: live.assign(e=np.asarray(v)).groupby("week").apply(lambda q: q.e.corr(q.fp, method="spearman"))
               for k, v in est.items()}
        for k in est:
            print(f"{k:28} order {rho[k].mean():.3f}  over board {x.ci(rho[k] - rho['board'])}"
                  f"  short of consensus {x.ci(rho[k] - rho['consensus'])}")


if __name__ == "__main__":
    main()
