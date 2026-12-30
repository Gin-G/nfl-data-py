"""Do the yards and catches projections beat a player's own recent average?

The points headline was tested against "average the last five games" long ago
(EXPERIMENTS.md, roadmap item 1). The component lines never were, per game, and
they are what sharp-edge prices props with. Reads the cached leakage-free boards
(2021-25, each trained on earlier seasons) and, with LIVE=1, what the API
published for 2026. No training.

The cached boards hold the RAW network components: evaluate.backtest blends the
points headline only. ``ship`` applies the 50/50 trailing-5 blend production adds.

    python experiments/component_skill.py
"""
import json
import os
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CACHE = Path(__file__).parent / "_cache"
STATS = {"receiving_yards": ["WR", "TE", "RB"], "receptions": ["WR", "TE", "RB"],
         "rushing_yards": ["RB", "QB"], "passing_yards": ["QB"]}
# Trailing-5 level at which FanDuel starts posting a line, roughly.
PROP = {"receiving_yards": 20, "receptions": 2, "rushing_yards": 20, "passing_yards": 150}
RNG = np.random.default_rng(0)


def actuals():
    want = ["player_id", "season", "week", "season_type", *STATS]
    from nfl_projections import config
    old = pd.read_csv(config.DATASET_PATH, usecols=want, low_memory=False)
    old = old[old.season < 2026]
    new = pd.read_parquet("https://github.com/nflverse/nflverse-data/releases/download/"
                          "stats_player/stats_player_week_2026.parquet")
    s = pd.concat([old, new[want]], ignore_index=True)
    s["week"] = pd.to_numeric(s.week, errors="coerce")
    s = s[(s.season_type == "REG") & (s.season >= 2019)]
    return (s.drop_duplicates(["player_id", "season", "week"])
            .sort_values(["player_id", "season", "week"]).reset_index(drop=True))


def baselines(s):
    """Averages of games strictly before each one."""
    out = s[["player_id", "season", "week"]].copy()
    for stat in STATS:
        x = s[stat].fillna(0.0)
        out[f"{stat}_act"] = x
        g = x.groupby(s.player_id)
        for n in (3, 5, 8, 16):
            out[f"{stat}_avg{n}"] = g.transform(
                lambda v, n=n: v.shift().rolling(n, min_periods=min(3, n)).mean())
        out[f"{stat}_ewm"] = g.transform(
            lambda v: v.shift().ewm(halflife=5, min_periods=3).mean())
    return out


def live():
    def get(week):
        url = f"https://nfl-api.nickknows.net/projections/?season=2026&week={week}&limit=2000"
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=60) as r:
            return pd.DataFrame(json.load(r)["data"])
    path = CACHE / "published_2026_w1_16.parquet"
    if not path.exists():       # one at a time: this is the production API
        pd.concat([get(w) for w in range(1, 17)], ignore_index=True).to_parquet(path)
    d = pd.read_parquet(path)
    sch = pd.read_csv("https://github.com/nflverse/nfldata/raw/master/data/games.csv")
    sch = sch[(sch.season == 2026) & (sch.game_type == "REG")]
    day = {(w, t): g for w, h, a, g in zip(sch.week, sch.home_team, sch.away_team, sch.gameday)
           for t in (h, a)}
    made = pd.to_datetime(d.computed_at).dt.date.astype(str)
    late = made > pd.Series([day.get(k, "0") for k in zip(d.week, d.team)], index=d.index)
    print(f"live 2026: {len(d)} rows, dropped {late.sum()} computed after gameday; "
          f"types {d.prediction_type.value_counts().to_dict()}")
    return d[~late]


def ci(delta, block):
    """Mean paired gain, resampling whole weeks."""
    t = pd.DataFrame({"d": delta, "b": block}).groupby("b").d.agg(["sum", "count"]).to_numpy()
    i = RNG.integers(0, len(t), (4000, len(t)))
    m = t[i, 0].sum(1) / t[i, 1].sum(1)
    return delta.mean(), *np.percentile(m, [2.5, 97.5])


def rescaled(q, cols, target, fold):
    """Least-squares fit of the result on ``cols``, each fold scored by the others.

    MAE rewards a number that sits near the median, and yards are skewed, so a
    projection that merely runs low looks skilful. This puts every candidate on
    the same scale first; what is left is information.
    """
    x = np.column_stack([np.ones(len(q)), q[cols].to_numpy(float)])
    y, out = q[target].to_numpy(float), np.empty(len(q))
    for f in np.unique(fold):
        t = fold != f
        out[~t] = x[~t] @ np.linalg.lstsq(x[t], y[t], rcond=None)[0]
    return out


def skill(d, title, fold):
    print(f"\n=== {title}, same scale (squared error; higher R2 is better)")
    for stat, positions in STATS.items():
        for pop in ("all", "prop"):
            avgs = [f"{stat}_{b}" for b in ("avg5", "avg16", "ewm")]
            q = d[d.position.isin(positions)].dropna(subset=[stat, *avgs, f"{stat}_avg8"])
            if pop == "prop":
                q = q[q[f"{stat}_avg8"] >= PROP[stat]]
            q = q.reset_index(drop=True)
            f, act = q[fold].to_numpy(), f"{stat}_act"
            fits = {"avg5": [avgs[0]], "avg16": [avgs[1]], "averages": avgs, "model": [stat],
                    "model+averages": [stat, *avgs]}
            se = {k: (rescaled(q, c, act, f) - q[act]) ** 2 for k, c in fits.items()}
            var = ((q[act] - q[act].mean()) ** 2).mean()
            blk = q.season * 100 + q.week
            say = []
            for a, b in (("avg5", "model"), ("averages", "model"), ("averages", "model+averages")):
                m, lo, hi = ci((se[a] - se[b]) / var, blk)
                say.append(f"{b} over {a} {m:+.3f} [{lo:+.3f},{hi:+.3f}]")
            print(f"{stat:16}{pop:5} n={len(q):6} R2 "
                  + " ".join(f"{k} {1 - v.mean() / var:.3f}" for k, v in se.items()) + " | " + "; ".join(say))


def ship(d):
    """The blend production applies to each component (blend.py)."""
    from nfl_projections.blend import COMPONENT_MODEL_WEIGHT as w
    d = d.copy()
    for stat in STATS:
        d[stat] = (w * d[stat] + (1 - w) * d[f"{stat}_avg5"]).clip(lower=0).fillna(d[stat])
    return d


def swap(d, title, fold):
    """The shipped line is half network, half last five games. Same half, longer memory.

    Undoes the trailing-5 half arithmetically. Rows where the shipped blend
    skipped it (under three games) are already out: the averages need three.
    """
    print(f"\n=== {title}: replace the trailing-5 half")
    for stat, positions in STATS.items():
        q = d[d.position.isin(positions)].dropna(subset=[stat, *[f"{stat}_{b}" for b in ("avg5", "avg8", "avg16", "ewm")]])
        q = q[q[f"{stat}_avg8"] >= PROP[stat]].reset_index(drop=True)
        act, blk, f = q[f"{stat}_act"], q.season * 100 + q.week, q[fold].to_numpy()
        var = ((act - act.mean()) ** 2).mean()
        new = {"now": q[stat], **{b: (q[stat] + 0.5 * (q[f"{stat}_{b}"] - q[f"{stat}_avg5"])).clip(lower=0)
                                  for b in ("avg16", "ewm")}}
        for k, v in new.items():
            q[k] = v
        mae = {k: (v - act).abs() for k, v in new.items()}
        se = {k: (rescaled(q, [k], f"{stat}_act", f) - act) ** 2 for k in new}
        for k in ("avg16", "ewm"):
            m, r = ci(mae["now"] - mae[k], blk), ci((se["now"] - se[k]) / var, blk)
            by = ((se["now"] - se[k]) / var).groupby(q[fold]).mean()
            print(f"{stat:16}{k:6} n={len(q):6} MAE {mae['now'].mean():.3f} -> {mae[k].mean():.3f} "
                  f"({m[0]:+.3f} [{m[1]:+.3f},{m[2]:+.3f}]) | R2 {1 - se['now'].mean() / var:.3f} -> "
                  f"{1 - se[k].mean() / var:.3f} ({r[0]:+.3f} [{r[1]:+.3f},{r[2]:+.3f}]) | better in "
                  f"{(by > 0).sum()} of {len(by)} {fold}s")


def table(d, title):
    print(f"\n=== {title}")
    for stat, positions in STATS.items():
        for pop in ("all", "prop"):
            for pos in ([None, *positions] if pop == "prop" and len(positions) > 1 else [None]):
                q = d[d.position.isin([pos] if pos else positions)]
                cols = [f"{stat}_{b}" for b in ("avg5", "avg8", "avg16", "ewm")]
                q = q.dropna(subset=[stat, *cols])
                if pop == "prop":
                    q = q[q[f"{stat}_avg8"] >= PROP[stat]]
                if len(q) < 100:
                    continue
                a = q[f"{stat}_act"]
                err = {"model": (q[stat] - a).abs(), **{c.split("_")[-1]: (q[c] - a).abs() for c in cols}}
                blk = q.season * 100 + q.week
                best = min((k for k in err if k != "model"), key=lambda k: err[k].mean())
                g5 = ci(err["avg5"] - err["model"], blk)
                gb = ci(err[best] - err["model"], blk)
                r = {"model": np.corrcoef(q[stat], a)[0, 1],
                     best: np.corrcoef(q[f"{stat}_{best}"], a)[0, 1]}
                print(f"{stat:16}{pop:5}{pos or 'all':4} n={len(q):6} MAE "
                      + " ".join(f"{k} {v.mean():.2f}" for k, v in err.items())
                      + f" | beats avg5 by {g5[0]:+.2f} [{g5[1]:+.2f},{g5[2]:+.2f}]"
                      f" ({g5[0] / err['avg5'].mean():.1%}), {best} by {gb[0]:+.2f} [{gb[1]:+.2f},{gb[2]:+.2f}]"
                      f" | corr {r['model']:.3f} v {r[best]:.3f} | bias {(q[stat] - a).mean():+.2f}")


if __name__ == "__main__":
    base = baselines(actuals())
    boards = pd.concat([pd.read_parquet(CACHE / f"blitz_board_{y}_1s60e.parquet")
                        for y in range(2021, 2026)], ignore_index=True)
    key = ["player_id", "season", "week"]
    boards = boards.drop_duplicates(key).merge(base, on=key, how="inner")
    skill(boards, "RAW network, backtest 2021-25", "season")
    boards = ship(boards)
    table(boards, "Backtest boards 2021-25 (one seed, trained on earlier seasons)")
    skill(boards, "Backtest boards 2021-25", "season")
    swap(boards, "Backtest boards 2021-25", "season")
    for stat in ("receiving_yards", "receptions"):
        q = boards.dropna(subset=[f"{stat}_avg5"]); q = q[q[f"{stat}_avg8"] >= PROP[stat]]
        e = (q[f"{stat}_avg5"] - q[f"{stat}_act"]).abs() - (q[stat] - q[f"{stat}_act"]).abs()
        print(stat, "gain over avg5 by season", e.groupby(q.season).mean().round(3).to_dict())
    if os.environ.get("LIVE"):
        l = live()
        l = l.drop_duplicates(key).merge(base, on=key, how="inner")
        table(l, "Published live, 2026 weeks 1-16")
        skill(l, "Published live, 2026 weeks 1-16", "week")
        swap(l, "Published live, 2026 weeks 1-16", "week")
        if os.environ.get("KEEP"):
            l.to_parquet(os.environ["KEEP"])
