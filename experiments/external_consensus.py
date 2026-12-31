"""Does the board beat FantasyPros' expert consensus?

nflverse republishes FantasyPros' weekly consensus rankings every Friday
(dynastyprocess/data, what nflreadpy.load_ff_rankings("all") reads), so this
needs no scraping. They are ranks, not points, so the comparison is about order;
for a points error the rank goes through a curve fitted on earlier seasons.

Only games after that Friday count. Players: those who played and that EITHER
side ranks as startable, so neither gets to pick the population. The consensus
is ranked for full PPR and FanDuel scores half; ``--ppr`` scores the results
(and lifts ours by half our catches) in PPR, which hands it home advantage.

    python experiments/external_consensus.py [--ppr]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from nfl_projections.scoring import fanduel_points_from_stats

CACHE = Path(__file__).parent / "_cache"
FILES = "https://github.com/dynastyprocess/data/raw/master/files/"
STATS = "https://github.com/nflverse/nflverse-data/releases/download/stats_player/stats_player_week_{}.parquet"
DEPTH = {"QB": 24, "RB": 36, "WR": 48, "TE": 18}     # startable by either side
STARTERS = {"QB": 12, "RB": 24, "WR": 36, "TE": 12}
PPR = "--ppr" in sys.argv
RNG = np.random.default_rng(0)


def cached(name, url, **kw):
    path = CACHE / name
    if not path.exists():
        (pd.read_csv(url, low_memory=False, **kw) if url.endswith("csv")
         else pd.read_parquet(url, **kw)).to_parquet(path)
    return pd.read_parquet(path)


def games():
    g = cached("games_all.parquet", "https://github.com/nflverse/nfldata/raw/master/data/games.csv",
               usecols=["season", "game_type", "week", "gameday", "home_team", "away_team"])
    g = g[(g.game_type == "REG") & (g.season >= 2021)]
    return pd.concat([g.rename(columns={s: "team"})[["season", "week", "gameday", "team"]]
                      for s in ("home_team", "away_team")])


def consensus(g):
    e = cached("fp_ecr.parquet", FILES + "db_fpecr.parquet",
               columns=["id", "player", "pos", "ecr", "page_type", "scrape_date"])
    e = e[e.page_type.isin([f"weekly-{p.lower()}" for p in DEPTH])].copy()
    e["scrape_date"] = e.scrape_date.astype(str).str[:10]
    e["position"] = e.page_type.str[-2:].str.upper()
    first = g.groupby(["season", "week"]).gameday.agg(["min", "max"]).reset_index()
    weeks = []
    for d in e.scrape_date.unique():
        # Friday sits between a week's Thursday opener and its Monday close.
        w = first[(first["min"] <= str(pd.Timestamp(d) + pd.Timedelta(days=2))[:10]) & (first["max"] > d)]
        if len(w):
            weeks.append((d, w.iloc[0].season, w.iloc[0].week))
    w = pd.DataFrame(weeks, columns=["scrape_date", "season", "week"])
    w = w.sort_values("scrape_date").drop_duplicates(["season", "week"], keep="last")
    e = e.merge(w, on="scrape_date")
    ids = cached("ff_playerids.parquet", FILES + "db_playerids.csv", usecols=["fantasypros_id", "gsis_id"])
    ids = ids.dropna().assign(id=lambda x: x.fantasypros_id.astype(float).astype(int).astype(str))
    e["id"] = e.id.astype(str)
    e = e.merge(ids[["id", "gsis_id"]].drop_duplicates("id"), on="id", how="left")
    e["fp_rank"] = e.groupby(["season", "week", "position"]).ecr.rank(method="first")
    top = e[e.fp_rank <= e.position.map(DEPTH)]
    print(f"consensus: {len(w)} weeks; startable players matched to an id {top.gsis_id.notna().mean():.1%}")
    return e.dropna(subset=["gsis_id"]).rename(columns={"gsis_id": "player_id"})[
        ["player_id", "player", "position", "season", "week", "scrape_date", "fp_rank"]]


def actuals():
    out = []
    for y in range(2021, 2027):
        s = cached(f"stats_player_week_{y}.parquet", STATS.format(y))
        s = s[s.season_type == "REG"].copy()
        s["fp"] = fanduel_points_from_stats(s) + (0.5 * s.receptions.fillna(0) if PPR else 0)
        out.append(s[["player_id", "season", "week", "team", "fp"]])
    return pd.concat(out)


def boards():
    old = pd.concat([pd.read_parquet(CACHE / f"blitz_board_{y}_1s60e.parquet") for y in range(2021, 2026)])
    new = pd.read_parquet(CACHE / "published_2026_w1_16.parquet")
    new["predicted"] = new.projected_points
    new["made"] = new.computed_at.astype(str).str[:10]
    b = pd.concat([old, new])
    b["ours"] = b.predicted + (0.5 * b.receptions.fillna(0) if PPR else 0)
    return b[["player_id", "season", "week", "ours", "made"]]


def ci(per_week):
    v = np.asarray(per_week, float)
    m = v[RNG.integers(0, len(v), (4000, len(v)))].mean(1)
    return f"{v.mean():+.3f} [{np.percentile(m, 2.5):+.3f},{np.percentile(m, 97.5):+.3f}]"


def disagreements(q):
    """Pairs the two sides order differently: how many ours gets right, and wrong."""
    o, f, y = (q[c].to_numpy() for c in ("our_rank", "fp_rank", "fp"))
    i, j = np.triu_indices(len(q), 1)
    split = (o[i] < o[j]) != (f[i] < f[j])
    gain = np.where(o[i] < o[j], y[i] - y[j], y[j] - y[i])[split]
    return (gain > 0).sum(), (gain < 0).sum()


def report(d, title):
    print(f"\n=== {title}: {d.groupby(['season', 'week']).ngroups} weeks, {len(d)} player-weeks")
    for pos in ["ALL", *DEPTH]:
        rows = []
        for (_, _), wk in d.groupby(["season", "week"]):
            r = []
            for p, q in wk.groupby("position"):
                if pos not in ("ALL", p) or len(q) < 8:
                    continue
                n = STARTERS[p]
                w, l = disagreements(q)
                r.append((-q.our_rank.corr(q.fp, method="spearman"), -q.fp_rank.corr(q.fp, method="spearman"),
                          q.nsmallest(n, "our_rank").fp.mean() - q.nsmallest(n, "fp_rank").fp.mean(), w, l))
            rows.append(np.vstack([np.mean(r, 0), np.sum(r, 0)]))
        r = np.array(rows)
        win = r[:, 1, 3].sum() / r[:, 1, 3:5].sum()
        print(f"{pos:4} order: ours {r[:, 0, 0].mean():.3f} consensus {r[:, 0, 1].mean():.3f} "
              f"diff {ci(r[:, 0, 0] - r[:, 0, 1])} | starters' points {ci(r[:, 0, 2])} | "
              f"split pairs we win {win:.1%} of {int(r[:, 1, 3:5].sum())}")


def points(d, train, title):
    """Same scale: each side's number refitted, scored on weeks it did not see."""
    d = d.copy()
    curve = {}
    for p, q in train.groupby("position"):
        x = np.log(q.fp_rank)
        curve[p] = np.polyfit(x, q.fp, 2)
    d["fp_pts"] = [np.polyval(curve[p], np.log(r)) for p, r in zip(d.position, d.fp_rank)]
    d["wk"] = d.season * 100 + d.week
    print(f"\n--- {title}: points")
    for pos in ["ALL", *DEPTH]:
        q = (d if pos == "ALL" else d[d.position == pos]).reset_index(drop=True)
        est = {"ours as published": q.ours, "consensus curve": q.fp_pts}
        for name, cols in (("ours", ["ours"]), ("cons", ["fp_pts"]), ("both", ["ours", "fp_pts"])):
            x, out = np.column_stack([np.ones(len(q)), q[cols]]), np.empty(len(q))
            for w in q.wk.unique():
                t = (q.wk != w).to_numpy()
                out[~t] = x[~t] @ np.linalg.lstsq(x[t], q.fp[t], rcond=None)[0]
            est[f"{name} refit"] = pd.Series(out)
        err = {k: (v - q.fp).abs() for k, v in est.items()}
        var = ((q.fp - q.fp.mean()) ** 2).mean()
        r2 = {k: 1 - ((v - q.fp) ** 2).mean() / var for k, v in est.items()}
        gap, own = (((est[f"{k} refit"] - q.fp) ** 2 - (est["both refit"] - q.fp) ** 2).groupby(q.wk).mean() / var
                    for k in ("ours", "cons"))
        beta = np.linalg.lstsq(np.column_stack([np.ones(len(q)), q.ours, q.fp_pts]), q.fp, rcond=None)[0]
        print(f"{pos:4} n={len(q):5} MAE " + " ".join(f"{k} {v.mean():.2f}" for k, v in err.items())
              + " | R2 " + " ".join(f"{k.split()[0]} {r2[k]:.3f}" for k in list(est)[2:])
              + f" | adding consensus {ci(gap)}, adding ours to it {ci(own)} | weights ours {beta[1]:.2f} cons {beta[2]:.2f}"
              + f" | bias ours {(q.ours - q.fp).mean():+.2f}")


def matched():
    g = games()
    d = consensus(g).merge(actuals(), on=["player_id", "season", "week"])
    d = d.merge(g, on=["season", "week", "team"])
    d = d[d.gameday > d.scrape_date]
    b = boards()
    d = d.merge(b.drop_duplicates(["player_id", "season", "week"]), on=["player_id", "season", "week"], how="left")
    key = ["season", "week", "position"]
    top = d[d.fp_rank <= d.position.map(DEPTH)]
    print("consensus starters who played but we had no row for:",
          top.ours.isna().groupby(top.season).mean().round(3).to_dict())
    print("computed after gameday, dropped:", int((d.made > d.gameday).sum()))
    d = d[d.ours.notna() & ~(d.made > d.gameday)].copy()
    d["our_rank"] = d.groupby(key).ours.rank(ascending=False, method="first")
    d["fp_rank"] = d.groupby(key).fp_rank.rank(method="first")
    d = d[(d.our_rank <= d.position.map(DEPTH)) | (d.fp_rank <= d.position.map(DEPTH))]
    return d


def main():
    d = matched()
    live, back = d[d.season == 2026], d[d.season < 2026]
    report(live, "PUBLISHED 2026")
    report(live[live.made < live.scrape_date], "PUBLISHED 2026, ours made before that Friday")
    report(live[live.made >= live.scrape_date], "PUBLISHED 2026, ours made that Friday or later")
    report(back, "BACKTEST 2021-25 (1 seed, no injury or depth-chart layer: a handicap)")
    points(live, back, "PUBLISHED 2026")
    points(back, back, "BACKTEST 2021-25 (curve fitted on the same seasons)")


if __name__ == "__main__":
    main()
