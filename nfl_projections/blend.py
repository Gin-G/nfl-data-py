"""Blend the network's projection with the player's recent scoring form.

The network is trained to minimize per-game error on a target with enormous
single-game variance, so the error-minimizing prediction is a heavily shrunk
one. Measured on the 2025 backtest, predicted spread across players is only
0.33 (QB) to 0.70 (RB/WR/TE) of the actual spread, and the regression of actual
on predicted has slope 1.38-2.18 instead of 1.0. The model ranks players *worse*
than simply averaging their last five games (QB season-mean correlation 0.711
vs the naive 0.782) even though it beats that average on per-game MAE.

That shrinkage is correct for MAE and wrong for every use that compares players:
season boards, tiers, "is Allen better than Goff". The two predictors have
different biases, so blending them beats both. Weights fitted on the 2024
backtest and applied unchanged to 2025 improved per-game MAE, ranking
correlation and spread simultaneously: overall MAE 4.178 -> 4.124, QB
correlation 0.711 -> 0.779, QB spread 0.33 -> 0.65 of actual, and the
regression of actual on predicted from slope 2.18 to 1.20.

The naive side is `fanduel_fantasy_points_roll5`, which is already one of the
network's own input features — the network has this information and
under-weights it. The blend just restores some of that weight.
"""

import numpy as np
import pandas as pd

# Weight on the model; the remainder goes to trailing-5 form. Each season's own
# MAE-optimal weights differ (2024 wanted 0.5/0.3/0.3/0.7, 2025 wanted
# 0.6/0.6/0.7/0.7), so these sit between them — and land within 0.02 MAE of
# each season's optimum on BOTH seasons. The curve is flat from ~0.3 to ~0.7,
# so nothing here is knife-edge.
DEFAULT_MODEL_WEIGHTS = {"QB": 0.5, "RB": 0.5, "WR": 0.5, "TE": 0.6}
DEFAULT_WEIGHT = 0.5

# Projecting a season that hasn't started is a different problem: there is no
# current form, and the prior season's FULL average beats its last five games
# at predicting the next season (correlation 0.919 vs 0.886 over 2022-25).
# Measured on a preseason-board test — 2025 week-1 projections, which see only
# 2024, scored against 2025 season averages — blending against the season
# average cut MAE hard: QB 4.18 -> 3.29, WR 2.54 -> 2.10, RB 2.66 -> 2.39,
# TE 1.98 -> 1.82. The optimum also sits lower (more weight on history).
PRESEASON_MODEL_WEIGHTS = {"QB": 0.4, "RB": 0.5, "WR": 0.4, "TE": 0.4}
PRESEASON_WEIGHT = 0.4

RECENT_FORM_COL = "fanduel_fantasy_points_roll5"   # in-season: current form
SEASON_FORM_COL = "avg_fppg"                       # preseason: points per game
                                                   # entering the week (expanding,
                                                   # carries over from last season)

# The component stat lines shrink toward the positional mean the same way the
# points did, and it shows most where the true value is near zero: the model
# would not project a QB below ~8 rushing yards a game when Matthew Stafford
# actually gained 0.1 (Cousins 0.7, Goff 2.6). Over a season that reads as ~160
# rushing yards for a quarterback who gained one. Ordering is fine —
# correlation 0.92 — so this is a scale problem, and blending each component
# against that player's own trailing average for THAT stat fixes it.
#
# Season-level per-game MAE on the 2025 backtest, raw -> 50/50 blend:
#   QB passing_yards 25.37 -> 17.10   QB rushing_yards 4.49 -> 2.81
#   RB rushing_yards  7.23 ->  4.79   RB receiving_yards 3.43 -> 2.00
#   WR receiving_yards 6.45 -> 4.13   TE receiving_yards 4.73 -> 2.86
# A 30-45% cut at every component. (A fitted affine recalibration on top wins a
# further ~5-15% on 9 of 11 components but needs a per-position calibration
# artifact carried with the model — measured, deliberately not shipped.)
COMPONENT_FORM_COLS = {
    "passing_yards": "passing_yards_roll5",
    "rushing_yards": "rushing_yards_roll5",
    "receiving_yards": "receiving_yards_roll5",
    "receptions": "receptions_roll5",
}
COMPONENT_MODEL_WEIGHT = 0.5

# Five games is a noisy sample of yards and catches. The same 50/50 blend
# against an average that fades old games (weight halves every five) misses by
# less on all four stats in the 2021-25 backtest (receiving yards 23.73 ->
# 23.29, catches 1.696 -> 1.670), and better in 5 of 5 seasons, and on the
# published 2026 receiving lines (EXPERIMENTS.md, 2026-12-30). Neither the
# half-life nor the 50/50 weight was tuned. Points keep trailing-5 form.
COMPONENT_FORM_HALFLIFE = 5

# The 2026 season switched over between weeks: week 17 was already being bet on
# and its projections are refreshed up to its last game.
FADING_FORM_START = (2026, 18)


def uses_fading_form(season, week):
    """False only for the 2026 weeks projected before the switch."""
    first_season, first_week = FADING_FORM_START
    return season != first_season or int(week) >= first_week


def component_form(games, halflife=COMPONENT_FORM_HALFLIFE):
    """Fading average of each component over a player's games, playoffs included.

    ``games`` is one player's history without season-average rows. Returns
    ``{stat: average}`` for the components it has columns for.
    """
    week = pd.to_numeric(games["week"], errors="coerce")
    games = games.assign(_week=week).sort_values(["season", "_week"])
    out = {}
    for stat in COMPONENT_FORM_COLS:
        if stat in games.columns and len(games):
            x = pd.to_numeric(games[stat], errors="coerce").fillna(0.0)
            out[stat] = float(x.ewm(halflife=halflife).mean().iloc[-1])
    return out


# A trailing "5-game average" is built with min_periods=1, so it can be a single
# game. Below this many games the window is not form, it is one number, and the
# blend falls back to the model.
#
# GUARD RAIL, NOT A MEASURED WIN — say so rather than dressing it up. On 2025 it
# looked like a real gain (thin-window MAE 3.065 -> 2.825, overall -0.008) but
# that did not replicate on 2024 (2.971 -> 2.967, overall -0.0001). It is kept
# because it is never worse on either season and because trusting a one-game
# average as much as a five-game one is indefensible on its face; the benchmark
# population is mostly established players and barely exercises the case.
#
# Note this is NOT what protects a player like Jonathon Brooks (two seasons, two
# ACL tears, no recent snaps). The Projector routes anyone with fewer than two
# games in the season-or-prior window to the draft-capital rookie prior before
# any blending happens, so his projection never touches a stale stat line.
MIN_FORM_GAMES = 3


def form_adequacy(n_games):
    """How far to trust a player's trailing form, in [0, 1]."""
    if n_games is None:
        return 1.0
    return 1.0 if n_games >= MIN_FORM_GAMES else 0.0


def weights_for_mode(preseason=False):
    """Per-position model weights for the in-season or preseason blend."""
    return PRESEASON_MODEL_WEIGHTS if preseason else DEFAULT_MODEL_WEIGHTS


def form_col_for_mode(preseason=False):
    """Which form column to blend against in each mode."""
    return SEASON_FORM_COL if preseason else RECENT_FORM_COL


# The players who actually score want far less of the blend. The weights above
# were fitted on the whole backtest pool, a quarter of whom finish under a
# point, and for them leaning on trailing-5 form is right. For an established
# starter, trailing-5 form is mostly noise around a level the network already
# knows, and pulling toward it costs accuracy. Measured on 5-seed 2024 and 2025
# boards (experiments/blend_sweep.py, EXPERIMENTS.md 2026-11-20), with the
# threshold and the weight fitted on one season and scored on the other:
#   full pool MAE -0.024 [-0.043, -0.006] on 2024, -0.025 [-0.053, +0.001] on 2025;
#   WR -0.060 on 2024; RB -0.027 and TE -0.034 on 2025.
# The tier is a fixed points threshold on the player's trailing-16 FanDuel
# points per game (about the top 36 RB / 50 WR / 18 TE a week; the two seasons'
# fits agree to within 0.2 points at RB and WR; TE's differ by 0.9 and 6.5 is
# their mean) rather than a rank, so it does
# not depend on which players a given pool holds. QB is left out on purpose:
# every fit that moved the QB weight made QBs worse (+0.03 to +0.05).
# In-season only; a preseason board has its own weights.
TOP_TIER_FORM_GAMES = 16
TOP_TIER_THRESHOLDS = {"RB": 7.4, "WR": 7.3, "TE": 6.5}
TOP_TIER_MODEL_WEIGHTS = {"RB": 0.75, "WR": 0.95, "TE": 0.95}


def tier_form(points, n_games=TOP_TIER_FORM_GAMES):
    """Mean of the last ``n_games`` of an already time-ordered points series
    (regular season only is the caller's job); NaN when there are none."""
    p = pd.to_numeric(pd.Series(points), errors="coerce").dropna()
    return float(p.tail(n_games).mean()) if len(p) else float("nan")


def in_top_tier(position, form16):
    """True when a player's trailing-16 form puts them in the top tier."""
    thr = TOP_TIER_THRESHOLDS.get(position)
    if thr is None or form16 is None:
        return False
    try:
        f = float(form16)
    except (TypeError, ValueError):
        return False
    return not np.isnan(f) and f >= thr


# Trailing-five form is noise for a top receiver, but dropping form altogether
# left him low (8.6 against 10.6). A quarter of his number now comes from his own
# points averaged with a slow fade. On the production replica, 1,344 top-tier
# receiver weeks (experiments/receiver_usage.py --tier, EXPERIMENTS.md 2026-12-31):
#   MAE -0.054 [-0.098, -0.013], better in 2025 and 2026; order and starters' points up.
# The same weight on the last five games, the placebo, is not clear of zero.
# RB and TE gained nothing from it.
SLOW_FORM_HALFLIFE = 8
SLOW_FORM_WEIGHTS = {"WR": 0.25}


def slow_form(points, halflife=SLOW_FORM_HALFLIFE):
    """Fading average of an already time-ordered points series; NaN when empty."""
    p = pd.to_numeric(pd.Series(points), errors="coerce").dropna()
    return float(p.ewm(halflife=halflife).mean().iloc[-1]) if len(p) else float("nan")


def add_slow_form(value, position, form16, slow):
    """Mix ``slow`` into an in-season projection for the positions that gain from it."""
    w = SLOW_FORM_WEIGHTS.get(position, 0.0)
    if not w or slow is None or np.isnan(slow) or not in_top_tier(position, form16):
        return float(value)
    return (1.0 - w) * float(value) + w * float(slow)


def model_weight(position, weights=None, form16=None):
    """Model weight for a position; the rest goes to recent form.

    ``form16`` (the player's trailing-16 points per game) moves a player in the
    top tier to TOP_TIER_MODEL_WEIGHTS. It applies to the in-season weights
    only; pass nothing for a preseason board.
    """
    weights = DEFAULT_MODEL_WEIGHTS if weights is None else weights
    if weights is DEFAULT_MODEL_WEIGHTS and in_top_tier(position, form16):
        return float(TOP_TIER_MODEL_WEIGHTS[position])
    default = PRESEASON_WEIGHT if weights is PRESEASON_MODEL_WEIGHTS else DEFAULT_WEIGHT
    return float(weights.get(position, default))


def blend_value(projection, recent_form, position, weights=None, n_games=None,
                form16=None):
    """Blend one projection with one recent-form number.

    ``recent_form`` of None/NaN (a player with no scoring history — rookies,
    debutants) leaves the projection untouched: there is no form to blend.
    ``n_games`` is how many games back the form window, and shrinks the weight
    on it when that is too few to mean anything (see MIN_FORM_GAMES).
    ``form16`` is the top-tier key (see TOP_TIER_THRESHOLDS).
    """
    if recent_form is None or (isinstance(recent_form, float) and np.isnan(recent_form)):
        return float(projection)
    form_w = (1.0 - model_weight(position, weights, form16)) * form_adequacy(n_games)
    return (1.0 - form_w) * float(projection) + form_w * float(recent_form)


def blend_component_value(projection, form, weight=COMPONENT_MODEL_WEIGHT,
                          n_games=None):
    """Blend one component stat with the player's trailing average for it.

    Clipped at 0 — a blend toward a near-zero trailing average can otherwise go
    slightly negative, and no one rushes for -3 yards a game in expectation.
    Missing form (no history) leaves the projection alone, and a window too thin
    to be form falls back to the model (see MIN_FORM_GAMES).
    """
    if form is None or (isinstance(form, float) and np.isnan(form)):
        return float(projection)
    form_w = (1.0 - weight) * form_adequacy(n_games)
    return max(0.0, (1.0 - form_w) * float(projection) + form_w * float(form))


def blend_components(result, stat_rows, weight=COMPONENT_MODEL_WEIGHT,
                     fallback_ratio=1.0, n_games=None, forms=None):
    """Blend every component in ``result`` that has a trailing column.

    ``result`` is a per-player prediction dict. Components with a rolling
    feature (yards, receptions) are blended against their own trailing average.
    Components without one — the TD stats, which have no rolling column — fall
    back to ``fallback_ratio``, the scaling the points blend applied, so they
    stay consistent with the projection they belong to.

    ``forms`` (see component_form) replaces the trailing-5 columns for the stats
    it holds.
    """
    out = dict(result)
    forms = forms or {}
    for stat, value in result.items():
        if stat == "fanduel_fantasy_points":
            continue
        col = COMPONENT_FORM_COLS.get(stat)
        if stat in forms:
            out[stat] = blend_component_value(value, forms[stat], weight, n_games=n_games)
        elif col and col in stat_rows.columns:
            form = pd.to_numeric(stat_rows[col], errors="coerce").iloc[0]
            out[stat] = blend_component_value(value, form, weight, n_games=n_games)
        else:
            out[stat] = value * fallback_ratio
    return out


def recent_form_from_rows(stat_rows, col=None, preseason=False):
    """Pull each player's scoring form out of their latest stat row.

    In-season that is the trailing-5 mean — a rolling mean over the player's
    last five games *including* the row's own game and spanning season
    boundaries, so on a player's most recent row it is exactly the form
    available for projecting his next game. For a preseason board it is the
    season average instead (see PRESEASON_MODEL_WEIGHTS).
    """
    col = col or form_col_for_mode(preseason)
    if col not in stat_rows.columns:
        return pd.Series(np.nan, index=stat_rows.index)
    return pd.to_numeric(stat_rows[col], errors="coerce")


def blend_frame(frame, recent_form, positions=None, weights=None,
                points_col="fanduel_fantasy_points", scale_cols=None):
    """Blend a whole projection frame in place-safe fashion; returns a copy.

    ``scale_cols`` (floor/ceiling/components) are scaled by the same ratio the
    blend applied to ``points_col``, so a band or a stat line stays consistent
    with its projection instead of drifting away from it.
    """
    out = frame.copy()
    if points_col not in out.columns:
        return out

    form = pd.to_numeric(pd.Series(recent_form, index=out.index), errors="coerce")
    if positions is None:
        positions = out["position"] if "position" in out.columns else pd.Series("", index=out.index)
    positions = pd.Series(positions, index=out.index).astype(str)

    w = positions.map(lambda p: model_weight(p, weights)).astype(float)
    base = pd.to_numeric(out[points_col], errors="coerce")
    blended = w * base + (1.0 - w) * form
    blended = blended.where(form.notna(), base)  # no history -> leave alone

    ratio = (blended / base.replace(0, np.nan)).fillna(1.0)
    out[points_col] = blended
    for col in (scale_cols or []):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce") * ratio
    return out
