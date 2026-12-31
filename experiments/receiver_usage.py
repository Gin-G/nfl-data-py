"""Does a receiver's own usage, mixed into the board, make it better?

The lead left by usage_board.py. Own games only (fading averages of points and
of targets and carries), so nothing about teammates is needed. Fitted on
2021-24, scored on the production replica of 2025 and 2026.

    python experiments/receiver_usage.py [--tier]
"""
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import external_consensus as x
import usage_board as u

SETS = {"points only": ["fp_3", "fp_8"],
        "points + work": ["fp_3", "fp_8", "work_1", "work_3", "work_8"],
        "work only": ["work_1", "work_3", "work_8"],
        "all own usage": u.SETS["own scoring"] + u.SETS["+ own usage"]}
TOP = {"RB": 36, "WR": 48, "TE": 18}


def frame():
    s = u.games().sort_values(["player_id", "season", "week"])
    g = s.groupby("player_id")
    for c in ("fp", "car_share", "tgt_share", "work"):
        for h in u.HALF:       # strictly before each game
            s[f"{c}_{h}"] = g[c].transform(lambda v, h=h: v.shift().ewm(halflife=h).mean())
    s["n"], s["stale"] = g.cumcount(), 0
    p = pd.concat([pd.read_parquet(x.CACHE / f"stats_player_week_{y}.parquet", columns=["player_id", "position"])
                   for y in range(2019, 2027)]).drop_duplicates("player_id")
    return s[s.n >= 2].merge(p, on="player_id")


def main():
    s = frame()
    h = pd.read_parquet(x.CACHE / "promo_e2e_history_pre162.parquet")[["player_id", "season", "week", "proposed"]]
    k = ["season", "week"]
    for pos in ("WR", "TE", "RB"):
        fit = s[(s.position == pos) & s.season.between(2021, 2024)]
        live = s[s.position == pos].merge(h.rename(columns={"proposed": "board"}), on=["player_id", *k])
        w = 0.2 + (fit.work_3 > 4)
        for name, cols in SETS.items():
            m = make_pipeline(StandardScaler(), RidgeCV(np.logspace(0, 4, 9))).fit(fit[cols], fit.fp, ridgecv__sample_weight=w)
            live["use"] = m.predict(live[cols]).clip(0)
            for wt in (0.25, 0.5):
                live["new"] = (1 - wt) * live.board + wt * live.use
                keep = (live.groupby(k).board.rank(ascending=False) <= TOP[pos]) | (
                    live.groupby(k).new.rank(ascending=False) <= TOP[pos])
                q = live[keep]
                g = q.groupby(k)
                rho = g.apply(lambda v: v.new.corr(v.fp, method="spearman") - v.board.corr(v.fp, method="spearman"))
                mae = lambda d: d.groupby(k).apply(lambda v: ((v.board - v.fp).abs() - (v.new - v.fp).abs()).mean())
                n = x.STARTERS[pos]
                pts = g.apply(lambda v: v.nlargest(n, "new").fp.mean() - v.nlargest(n, "board").fp.mean())
                # The same shift in level with no usage in it: is this only the board running low?
                lvl = q.assign(new=q.board + (q.new - q.board).groupby([q.season, q.week]).transform("mean"))
                print(f"{pos} {name:14} x{wt} order {x.ci(rho)} {rho.groupby('season').mean().round(3).to_dict()} | "
                      f"MAE {x.ci(mae(q))}, whole pool {x.ci(mae(live))}, level alone {mae(lvl).mean():+.3f} | "
                      f"starters {x.ci(pts)} {pts.groupby('season').mean().round(2).to_dict()}")


def top_tier():
    """The version that could ship: top-tier receivers only, no fitted model.

    A quarter of the number comes from his own points, averaged with a fade
    (half-life 8 games). Placebo: the same weight on the trailing five.
    """
    from nfl_projections.blend import TOP_TIER_THRESHOLDS

    s = frame()
    s["fp5"] = s.groupby("player_id").fp.transform(lambda v: v.shift().rolling(5, min_periods=1).mean())
    h = pd.read_parquet(x.CACHE / "promo_e2e_history_pre162.parquet")
    h = h[h.position == "WR"][["player_id", "season", "week", "proposed", "form16", "role_mult"]]
    d = s.merge(h.rename(columns={"proposed": "board"}), on=["player_id", "season", "week"])
    tier = d.form16 >= TOP_TIER_THRESHOLDS["WR"]
    k = ["season", "week"]
    print(f"top-tier receiver weeks: {tier.sum()}, board {d.board[tier].mean():.1f} actual {d.fp[tier].mean():.1f}")
    for name, col in (("fade 8", "fp_8"), ("fade 3", "fp_3"), ("last five", "fp5")):
        for wt in (0.15, 0.25, 0.4):
            d["new"] = d.board.where(~tier, (1 - wt) * d.board + wt * d[col] * d.role_mult)
            q = d[tier]
            mae = q.groupby(k).apply(lambda v: ((v.board - v.fp).abs() - (v.new - v.fp).abs()).mean())
            sq = q.groupby(k).apply(lambda v: ((v.board - v.fp) ** 2 - (v.new - v.fp) ** 2).mean())
            rho = q.groupby(k).apply(lambda v: v.new.corr(v.fp, method="spearman") - v.board.corr(v.fp, method="spearman"))
            pts = d.groupby(k).apply(lambda v: v.nlargest(36, "new").fp.mean() - v.nlargest(36, "board").fp.mean())
            yr = lambda v: v.groupby("season").mean().round(3).to_dict()
            print(f"{name:9} x{wt}: bias {(q.new - q.fp).mean():+.2f} MAE saved {x.ci(mae)} {yr(mae)} | sq {x.ci(sq)} | "
                  f"order {x.ci(rho)} {yr(rho)} | starters {x.ci(pts)} {yr(pts)}")


if __name__ == "__main__":
    top_tier() if "--tier" in sys.argv else main()
