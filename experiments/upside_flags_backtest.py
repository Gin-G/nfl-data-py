"""Do the upside flags find overachievers, on the board as it was actually priced?

Board: ``_cache/promo_e2e_history.parquet`` ``shipped`` - the production weekly
chain, verified exact against ``_predict_roster_row`` (2025 wk1-18, 2026 wk1-14).
Flags: ``nfl_projections.upside`` from trailing usage strictly before the week
and an out-set built two ways:

  friday   injury report Out/Doubtful, plus anyone not on his usage team's
           weekly roster as ACT or INA (IR, cut, retired, traded) - what is
           known by Friday
  gameday  friday + game-day inactives (roster INA) - known ~90 min pre-kick

Outcome, per scored player with board >= MIN_BOARD:
  boom   actual >= 1.5 x board and actual - board >= 6
  bust   actual <= 0.5 x board
  resid  actual - board

Expected rates come from the same position x board-quintile cell, so a flag is
credited only with what it adds over players projected the same. Week-cluster
bootstrap, 90% intervals. "Sometimes the upside just misses" is measured, not
hidden: the share of weeks the flagged group beat its expected boom rate.

    python experiments/upside_flags_backtest.py
"""
import pathlib
import warnings

import numpy as np
import pandas as pd

from nfl_projections import opportunity, upside

warnings.filterwarnings("ignore")
CACHE = pathlib.Path(__file__).parent / "_cache"
MIN_BOARD = 4.0
RNG = np.random.default_rng(20261216)


def out_sets(season, week, inj, ros, use, gameday):
    i = inj[(inj.season == season) & (inj.week == week)
            & inj.report_status.isin(["Out", "Doubtful"])]
    out = set(i.gsis_id.dropna())
    r = ros[(ros.season == season) & (pd.to_numeric(ros.week, errors="coerce") == week)]
    ok = {"ACT", "INA"} if not gameday else {"ACT"}
    active = set(zip(r[r.status.isin(ok)].gsis_id, r[r.status.isin(ok)].team))
    for pid, team in zip(use.player_id, use.team):
        if (pid, team) not in active:
            out.add(pid)
    return out


def build(gameday):
    board = pd.read_parquet(CACHE / "promo_e2e_history.parquet")
    board = board[board.actual.notna()].copy()
    weekly = opportunity.load_weekly([2025, 2026])
    frames = []
    for season in (2025, 2026):
        inj = pd.read_parquet(CACHE / f"inj_{season}.parquet")
        ros = pd.read_parquet(CACHE / f"ros_{season}.parquet")
        for week in sorted(board[board.season == season].week.unique()):
            if week < 3:
                continue
            u = upside.usage(weekly, season, week)
            if u.empty:
                continue
            f = upside.flags(u, out_sets(season, week, inj, ros, u, gameday))
            ctx = opportunity.opportunity_context(season, week, weekly)
            f = f.merge(ctx[["player_id", "volume_td_gap"]], on="player_id", how="left")
            f["season"], f["week"] = season, week
            frames.append(f)
    F = pd.concat(frames, ignore_index=True)
    d = board.merge(F.drop(columns=["team", "position"]), on=["season", "week", "player_id"],
                    how="left")
    d = d[d.shipped >= MIN_BOARD].copy()
    d["boom"] = (d.actual >= 1.5 * d.shipped) & (d.actual - d.shipped >= 6)
    d["bust"] = d.actual <= 0.5 * d.shipped
    d["resid"] = d.actual - d.shipped
    d["cell"] = d.position + d.groupby("position").shipped.transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop")).astype(str)
    for m in ("boom", "bust", "resid"):
        d[f"exp_{m}"] = d.groupby("cell")[m].transform("mean")
    catcher = d.tgt_share.fillna(0) >= upside.CATCHER_TGT_MIN
    d["f_next_up"] = d.next_up.fillna(False).astype(bool)
    d["f_steps_up"] = (d.steps_up.fillna(0) > 0) & ~d.f_next_up
    d["f_vacated_tgt"] = catcher & (d.vacated_tgt.fillna(0) >= upside.VACATED_TGT_MIN) \
        & d.position.isin(["RB", "WR", "TE"])
    d["f_qb_change"] = d.qb1_out.fillna(False).astype(bool) & d.position.isin(["WR", "TE"])
    d["f_td_gap"] = d.volume_td_gap.fillna(-99) >= upside.TD_GAP_MIN
    fl = [c for c in d.columns if c.startswith("f_")]
    d["f_any"] = d[fl].any(axis=1)
    return d


def boot(g, col, n=3000):
    wk = [x for _, x in g.groupby(["season", "week"])]
    obs = np.array([x[col].sum() for x in wk])
    exp = np.array([x[f"exp_{col}"].sum() for x in wk])
    cnt = np.array([len(x) for x in wk])
    idx = RNG.integers(0, len(wk), (n, len(wk)))
    lift = (obs[idx].sum(1) - exp[idx].sum(1)) / cnt[idx].sum(1)
    return np.percentile(lift, 5), np.percentile(lift, 95)


def report(d, label):
    print(f"\n===== {label}: {len(d)} player-weeks (board >= {MIN_BOARD}), "
          f"{d.groupby(['season', 'week']).ngroups} weeks; base boom {d.boom.mean():.1%} "
          f"bust {d.bust.mean():.1%}")
    print(f"{'flag':16}{'n':>6}{'boom':>8}{'exp':>7}{'lift':>8}{'90% CI':>18}"
          f"{'bust':>7}{'exp':>7}{'resid':>8}{'exp':>7}{'wks+':>8}")
    for f in [c for c in d.columns if c.startswith("f_")]:
        g = d[d[f]]
        if len(g) < 10:
            print(f"{f:16}{len(g):6}  (too few)")
            continue
        lo, hi = boot(g, "boom")
        rlo, rhi = boot(g, "resid")
        wk = g.groupby(["season", "week"]).apply(lambda x: x.boom.sum() > x.exp_boom.sum())
        print(f"{f:16}{len(g):6}{g.boom.mean():8.1%}{g.exp_boom.mean():7.1%}"
              f"{g.boom.mean() - g.exp_boom.mean():+8.1%}  [{lo:+.1%},{hi:+.1%}]"
              f"{g.bust.mean():7.1%}{g.exp_bust.mean():7.1%}"
              f"{g.resid.mean():+8.2f}{g.exp_resid.mean():+7.2f}  {wk.mean():.0%} of {len(wk)}"
              f"   resid CI [{rlo:+.2f},{rhi:+.2f}]")
    for pos in ("QB", "RB", "WR", "TE"):
        g = d[d.f_any & (d.position == pos)]
        if len(g) >= 10:
            print(f"   any flag {pos}: n={len(g)} boom {g.boom.mean():.1%} vs exp "
                  f"{g.exp_boom.mean():.1%}; resid {g.resid.mean():+.2f} vs {g.exp_resid.mean():+.2f}")


if __name__ == "__main__":
    for gd in (False, True):
        d = build(gd)
        label = "GAMEDAY out-set" if gd else "FRIDAY out-set"
        report(d, label + " - all weeks")
        report(d[d.season == 2026], label + " - 2026 only")
        if not gd:
            d.to_parquet(CACHE / "upside_flags_backtest.parquet")
