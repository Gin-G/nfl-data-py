"""Do players on eliminated teams miss the board late in the season?

Eliminated = best possible record is still short of BOTH the conference's
current 7th-best win total and the division leader's (ties count half, no
tiebreakers, so it is conservative and flags teams a little late).
Weeks 14-17 only: week 18 is resting starters, a different question.
"""
import nflreadpy as nfl
import numpy as np
import pandas as pd

DIV = {t: d for d, ts in {
    "AFC E": "BUF MIA NE NYJ", "AFC N": "BAL CIN CLE PIT", "AFC S": "HOU IND JAX TEN", "AFC W": "DEN KC LAC LV",
    "NFC E": "DAL NYG PHI WAS", "NFC N": "CHI DET GB MIN", "NFC S": "ATL CAR NO TB", "NFC W": "ARI LA SEA SF",
}.items() for t in ts.split()}
YEARS = range(2021, 2026)


def eliminated(g, week):
    p = g[g.week < week]
    w = {t: 0.0 for t in DIV}
    for r in p.itertuples():
        d = r.home_score - r.away_score
        w[r.home_team] += (d > 0) + 0.5 * (d == 0)
        w[r.away_team] += (d < 0) + 0.5 * (d == 0)
    out = set()
    for t in DIV:
        left = ((g.week >= week) & ((g.home_team == t) | (g.away_team == t))).sum()
        conf = sorted((v for k, v in w.items() if DIV[k][:3] == DIV[t][:3]), reverse=True)
        lead = max(v for k, v in w.items() if DIV[k] == DIV[t])
        if w[t] + left < min(conf[6], lead):
            out.add(t)
    return out


def main():
    s = nfl.load_schedules(list(YEARS)).to_pandas()
    s = s[s.game_type == "REG"]
    rows = []
    for y in YEARS:
        b = pd.read_parquet(f"experiments/_cache/blitz_board_{y}_1s60e.parquet").drop_duplicates(["player_id", "week"])
        b["team"] = b.team.replace({"LAR": "LA", "JAC": "JAX"})
        assert set(b.team.dropna()) <= set(DIV), set(b.team.dropna()) - set(DIV)
        g = s[s.season == y]
        for w in range(14, 18):
            e = eliminated(g, w)
            q = g[g.week == w]
            opp = {**dict(zip(q.home_team, q.away_team)), **dict(zip(q.away_team, q.home_team))}
            x = b[b.week == w].copy()
            x["out"] = x.team.isin(e).astype(int)
            x["opp_out"] = x.team.map(opp).isin(e).astype(int)
            rows.append(x)
    d = pd.concat(rows)
    d["resid"] = d.actual - d.predicted
    d["cl"] = d.season.astype(str) + d.team
    rng = np.random.default_rng(0)

    def gap(x, c="out"):
        """Residual gap, CI from resampling whole team-seasons."""
        x = x.dropna(subset=["resid"])
        a = x.groupby("cl")[["resid", c]].apply(lambda k: pd.Series({
            "s1": k.resid[k[c] == 1].sum(), "n1": (k[c] == 1).sum(),
            "s0": k.resid[k[c] == 0].sum(), "n0": (k[c] == 0).sum()})).values
        i = rng.integers(0, len(a), (4000, len(a)))
        z = a[i].sum(1)
        b_ = z[:, 0] / z[:, 1] - z[:, 2] / z[:, 3]
        t = a.sum(0)
        return t[0] / t[1] - t[2] / t[3], np.nanpercentile(b_, [2.5, 97.5]), int(t[1]), int(t[3])

    for cut in (5, 8, 11):
        x = d[d.predicted >= cut]
        for c in ("out", "opp_out"):
            m, ci, n1, n0 = gap(x, c)
            print(f"proj>={cut:2d} {c:8s} {m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  n={n1} vs {n0}")
    for p in ("QB", "RB", "WR", "TE"):
        m, ci, n1, n0 = gap(d[(d.predicted >= 8) & (d.position == p)])
        print(f"{p} proj>=8 out {m:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]  n={n1} vs {n0}")
    x = d[d.predicted >= 8]
    for y, k in x.groupby("season"):
        print(y, round(k.resid[k.out == 1].mean() - k.resid[k.out == 0].mean(), 2), int(k.out.sum()))


if __name__ == "__main__":
    main()
