"""Re-fit ``roles.PROMOTION_INTO_STARTER["RB"]`` on the end-to-end frame.

Reads ``_cache/promo_e2e_history.parquet`` (written by promotion_endtoend.py, the
production-identical weekly chain) and re-prices only the RB2 whose RB1 is out,
on a grid of factors over the parameter-free lift:

    projection(f) = round(blended * role_mult * promo_lift * f, 1)

Everyone else keeps the shipped arm, so whole-board numbers move only through
these rows. Fit = 2025 + 2026 weeks < HOLD; holdout = 2026 weeks >= HOLD, the
weeks no earlier entry touched. Cluster bootstrap over weeks for the MAE
difference against the shipped 1.42.

    python experiments/promotion_into_starter_grid.py [HOLD]
"""
import pathlib
import sys

import numpy as np
import pandas as pd

CACHE = pathlib.Path(__file__).parent / "_cache"
GRID = [1.0, 1.2, 1.42, 1.6, 1.8, 2.0, 2.2, 2.5]
SHIPPED = 1.42
RNG = np.random.default_rng(20261216)


def target(d):
    return ((d.position == "RB") & (pd.to_numeric(d.rank_raw, errors="coerce") == 2)
            & (d.promo_lift > 1.0))   # an RB2 can only be promoted to 1



def price(d, f):
    base = d.blended * d.role_mult * d.promo_lift
    return np.array([round(float(v), 1) for v in base * f])


def overlap(d, col, n=12):
    out = []
    for _, g in d[d.position == "RB"].groupby(["season", "week"]):
        top = set(g.nlargest(n, "actual").player_id)
        out.append(len(set(g.nlargest(n, col).player_id) & top) / n)
    return float(np.mean(out))


def boot_diff(t, a, b, n=4000):
    wk = t.groupby(["season", "week"])
    keys = list(wk.groups)
    per = {k: ((g[a] - g.actual).abs().sum(), (g[b] - g.actual).abs().sum(), len(g))
           for k, g in wk}
    arr = np.array([per[k] for k in keys])
    idx = RNG.integers(0, len(keys), (n, len(keys)))
    s = arr[idx]
    diff = (s[..., 0].sum(1) - s[..., 1].sum(1)) / s[..., 2].sum(1)
    return np.percentile(diff, 5), np.percentile(diff, 95)


def report(d, label):
    t = d[d.is_target]
    print(f"\n=== {label}: {len(t)} RB2-into-RB1 player-weeks over "
          f"{t.groupby(['season', 'week']).ngroups} weeks; actual mean {t.actual.mean():.2f} "
          f"median {t.actual.median():.2f}")
    print(" factor   mean_proj  MAE    bias   med_err  RB_top12  dMAE_vs_1.42 (90% CI)")
    for f in GRID:
        col = f"f{f}"
        e = t.actual - t[col]
        lo, hi = boot_diff(t, col, f"f{SHIPPED}") if f != SHIPPED else (0.0, 0.0)
        print(f"  {f:4.2f}   {t[col].mean():6.2f}  {e.abs().mean():6.3f} {e.mean():+6.2f} "
              f"{e.median():+6.2f}   {overlap(d, col):.4f}   "
              f"{(e.abs().mean() - (t.actual - t[f'f{SHIPPED}']).abs().mean()):+.3f} "
              f"[{lo:+.3f},{hi:+.3f}]")


def main(hold):
    d = pd.read_parquet(CACHE / "promo_e2e_history.parquet")
    d = d[d.actual.notna()].copy()
    d["is_target"] = target(d)
    for f in GRID:
        col = f"f{f}"
        d[col] = d.shipped.astype(float)
        d.loc[d.is_target, col] = price(d[d.is_target], f)
    print("weeks:", d.groupby("season").week.agg(["min", "max"]).to_dict("index"))
    print("sanity: shipped == f1.42 on targets:",
          bool(np.allclose(d.loc[d.is_target, "shipped"], d.loc[d.is_target, f"f{SHIPPED}"])))
    fit = d[(d.season == 2025) | (d.week < hold)]
    test = d[(d.season == 2026) & (d.week >= hold)]
    report(fit, f"FIT (2025 + 2026 wk<{hold})")
    report(test, f"HOLDOUT (2026 wk>={hold})")
    report(d, "ALL")
    t = test[test.is_target]
    if len(t):
        print("\nholdout rows:")
        print(t[["week", "team", "player_name", "blended", "role_mult", "promo_lift",
                 f"f{SHIPPED}", "actual"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 11)
