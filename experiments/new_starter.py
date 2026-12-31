"""A backup who takes the job is projected off the games he spent on the bench.

Found from outliers against a hand-exported expert projection (2026 week 17:
Winston 8.0, Allar 7.6, Tucker 8.2). Reads the saved production replica
(promotion_endtoend.py, 2025 + 2026), which has the final injury report and the
depth chart of the week, so "starter" is what the board knew before kickoff.

The candidate pulls an effective starter toward a new starter's usual score,
by the share of his last five games he did not start:

    w = (1 - starts/5);  points = (1 - w) * board + w * usual

``usual`` comes from the other season, never the one being scored.

    python experiments/new_starter.py
"""
import numpy as np
import pandas as pd

import external_consensus as x

LEAD = {"QB": 18, "RB": 12}     # carries + throws (QB) or targets (RB): he had the job
MAX_STARTS = 3


def rows():
    h = pd.read_parquet(x.CACHE / "promo_e2e_history_pre162.parquet")
    s = pd.concat([x.cached(f"stats_player_week_{y}.parquet", x.STATS.format(y)) for y in range(2019, 2027)])
    s = s[s.season_type == "REG"].sort_values(["player_id", "season", "week"])
    s["work"] = s.carries.fillna(0) + np.where(s.position == "QB", s.attempts.fillna(0), s.targets.fillna(0))
    led = (s.work >= s.position.map(LEAD)).astype(float)
    s["starts"] = led.groupby(s.player_id).transform(lambda v: v.shift().rolling(5, min_periods=1).sum())
    s["games"] = s.groupby("player_id").cumcount().clip(upper=5)
    s["last"] = led.groupby(s.player_id).shift()
    h = h[h.position.isin(LEAD)].merge(s[["player_id", "season", "week", "work", "starts", "games", "last"]], how="left",
                                       on=["player_id", "season", "week"])
    h["starts"] = h.starts.fillna(0)
    h["board"] = h.proposed
    h["starter"] = (h["rank"] == 1) & h.on_chart | (h["rank"] == 2) & (h.promo > 1)
    return h


def main():
    h = rows()
    for pos in LEAD:
        d = h[h.position == pos].copy()
        rules = {"every new starter": d.starter & (d.starts <= MAX_STARTS)}
        if pos == "RB":     # the chart lists fullbacks as a team's first back
            rules = {"started 1-3 of last 5": d.starter & d.starts.between(1, MAX_STARTS),
                     "and started the last one": d.starter & d.starts.between(1, MAX_STARTS) & (d["last"] == 1)}
        for name, hit in rules.items():
            for strength in (0.5, 1.0):
                d["new"] = d.board
                for y in (2025, 2026):
                    # What a new starter usually scores, from the other season.
                    usual = d.loc[hit & (d.season != y), "actual"].mean()
                    w = strength * (1 - d.starts / 5)
                    m = hit & (d.season == y)
                    d.loc[m, "new"] = (1 - w[m]) * d.board[m] + w[m] * usual
                q = d[hit]
                gain = (q.board - q.actual).abs() - (q.new - q.actual).abs()
                wk = q.season * 100 + q.week
                key = [d.season, d.week]
                top = {"QB": 24, "RB": 36}[pos]
                keep = (d.groupby(["season", "week"]).board.rank(ascending=False) <= top) | (
                    d.groupby(["season", "week"]).new.rank(ascending=False) <= top)
                g = d[keep].groupby(["season", "week"])
                rho = g.apply(lambda v: v.new.corr(v.actual, method="spearman") - v.board.corr(v.actual, method="spearman"))
                n = x.STARTERS[pos]
                pts = g.apply(lambda v: v.nlargest(n, "new").actual.mean() - v.nlargest(n, "board").actual.mean())
                yr = gain.groupby(q.season).mean().round(2).to_dict()
                print(f"{pos} {name}, strength {strength}: n={len(q)} actual {q.actual.mean():.1f} board {q.board.mean():.1f} "
                      f"-> {q.new.mean():.1f} | MAE {(q.board - q.actual).abs().mean():.2f} -> {(q.new - q.actual).abs().mean():.2f} "
                      f"saved {x.ci(gain.groupby(wk).mean())} by season {yr} | order {x.ci(rho)} | starters' points {x.ci(pts)}")


if __name__ == "__main__":
    main()
