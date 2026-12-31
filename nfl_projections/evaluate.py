"""Season backtesting and comparison against external projections.

Backtest: train on seasons *before* the evaluation season (no leakage), then
for each week predict every player from their most recent prior game and
compare to what actually happened.

Compare: line our projections up against someone else's (e.g. a FantasyPros
CSV export) by normalized player name, and score both against actuals.
"""

import logging

import numpy as np
import pandas as pd

from . import config, features
from .utils import normalize_player_name, regular_games

logger = logging.getLogger(__name__)


def component_fantasy_points(pred_df):
    """FanDuel points recomputed from predicted stat components (vs the model's
    direct fantasy-points output). Fumbles aren't predicted, so treated as 0.

    Missing components broadcast as zero-arrays so the result always has one
    row per prediction (a single-target model predicts no components at all).
    """
    from .scoring import fanduel_points

    def g(col):
        if col in pred_df.columns:
            return pred_df[col].values
        return np.zeros(len(pred_df))

    return pd.Series(fanduel_points(
        passing_yards=g("passing_yards"), passing_tds=g("passing_tds"),
        interceptions=g("passing_interceptions"),
        rushing_yards=g("rushing_yards"), rushing_tds=g("rushing_tds"),
        receptions=g("receptions"), receiving_yards=g("receiving_yards"),
        receiving_tds=g("receiving_tds"), fumbles=0,
    ))


def _tier_form(prior_games, player_ids, points_col="fanduel_fantasy_points"):
    """Each player's trailing-16 regular-season points per game from the games
    before the week (blend.TOP_TIER_FORM_GAMES), aligned to ``player_ids``; the
    same window production reads (this season and last)."""
    from . import blend as blend_mod

    if points_col not in prior_games.columns:
        return np.full(len(player_ids), np.nan)
    g = prior_games[["player_id", "season", "week", points_col]].dropna(subset=[points_col])
    g = g.sort_values(["season", "week"]).groupby("player_id").tail(blend_mod.TOP_TIER_FORM_GAMES)
    means = g.groupby("player_id")[points_col].mean()
    return means.reindex(player_ids).to_numpy(dtype=float)


def _slow_form(prior_games, player_ids, points_col="fanduel_fantasy_points"):
    """blend.slow_form per player, from the games before the week."""
    from . import blend as blend_mod

    if points_col not in prior_games.columns:
        return np.full(len(player_ids), np.nan)
    g = prior_games.sort_values(["season", "week"])
    g = g[g["player_id"].isin(set(player_ids))]
    means = g.groupby("player_id")[points_col].apply(blend_mod.slow_form)
    return means.reindex(player_ids).to_numpy(dtype=float)


def _volume_adjust(prior_games, player_ids, positions, season):
    """volume.py's correction per player, from the games before the week: the
    trailing-5 regular-season form and this season's targets/carries."""
    from . import volume

    if "fanduel_fantasy_points" not in prior_games.columns:
        return np.zeros(len(player_ids))
    g = prior_games.sort_values(["season", "week"])
    by = {pid: grp for pid, grp in g.groupby("player_id")}
    out = np.zeros(len(player_ids))
    for i, (pid, pos) in enumerate(zip(player_ids, positions)):
        if pos not in volume.XFP_SLOPES or pid not in by:
            continue
        rows = by[pid]
        pts = pd.to_numeric(rows["fanduel_fantasy_points"], errors="coerce").dropna()
        form5 = float(pts.tail(5).mean()) if len(pts) else np.nan
        this = rows[pd.to_numeric(rows["season"], errors="coerce") == season]
        out[i] = volume.adjustment(pos, form5, volume.xfp_prior(pos, this))
    return out


def backtest(dataset, season, weeks=None, positions=None, trained=None,
             epochs=100, min_season=config.TRAINING_MIN_SEASON, use_opponent=False,
             schedule=None, loss="mse", scheme_form=None, include_coarse=True,
             target_cols=None, include_components=False, n_seeds=None,
             scale_targets=True, blend_form=True, volume_correction=None):
    """Backtest the model over a season. Returns a results DataFrame with one
    row per player-week: predicted vs. actual FanDuel points.

    Args:
        dataset: full historical dataset
        season: season to evaluate
        weeks: list of week numbers (default: every week with games)
        positions: restrict to positions (default QB/RB/WR/TE)
        trained: reuse an existing TrainedModel; when None, a model is
            trained on seasons strictly before `season`
        epochs: training epochs when training here
        n_seeds: seed-ensemble size when training here (default
            config.DEFAULT_N_SEEDS, matching production). Use 1 only for quick
            probes — single-seed results carry a +/-0.05 MAE seed lottery, so
            A/B deltas smaller than that are not readable.
        blend_form: blend the network output with trailing-5 form, as the
            Projector does (blend.py). Pass False to score the raw network.
        volume_correction: add volume.py's xFP correction for hot RBs/WRs (with
            the blend only). None follows volume.ENABLED, as the Projector does.
    """
    from . import model as model_mod
    from .opponent import OPPONENT_FEATURES

    positions = positions or config.POSITIONS

    if trained is None:
        train_df = dataset[dataset["season"] < season]
        if train_df.empty:
            raise ValueError(f"No data before season {season} to train on")

        train_matchup = None
        if use_opponent:
            from . import opponent

            print("Building opponent matchup table for training...")
            train_seasons = sorted(train_df["season"].unique())
            train_map = opponent.build_schedule_map(train_seasons, schedule=schedule)
            train_matchup = opponent.build_matchup_table(
                train_df, train_map, scheme_form=scheme_form,
                include_coarse=include_coarse,
            )

        n_seeds = config.DEFAULT_N_SEEDS if n_seeds is None else n_seeds
        print(f"Training backtest model on seasons < {season} ({n_seeds} seed(s))...")
        trained, _ = model_mod.train_ensemble(
            train_df, n_seeds=n_seeds, epochs=epochs, min_season=min_season,
            plot_path=None, matchup_table=train_matchup, loss=loss,
            target_cols=target_cols, scale_targets=scale_targets,
        )

    uses_opponent = any(c in OPPONENT_FEATURES for c in trained.numerical_features)
    eval_matchup = None
    if uses_opponent:
        from . import opponent

        eval_map = opponent.build_schedule_map([season], schedule=schedule)
        eval_matchup = opponent.build_matchup_table(
            dataset, eval_map, scheme_form=scheme_form, include_coarse=include_coarse,
        )

    # Feature history: keep every game (targets not required), same cleaning
    history = features.prepare_prediction_base(dataset, min_season=min_season)
    position_col = "position_x" if "position_x" in history.columns else "position"

    season_games = regular_games(dataset[dataset["season"] == season])
    season_games = season_games[season_games["position"].isin(positions)]
    if weeks is None:
        weeks = sorted(season_games["week"].unique())

    history_games = regular_games(history)
    # Only use games a bettor could have seen: this season or the prior one
    history_games = history_games[history_games["season"] >= season - 1]

    results = []
    for week in weeks:
        week_games = season_games[season_games["week"] == week]
        if week_games.empty:
            continue

        # Latest game strictly before this week for each player
        prior = history_games[
            (history_games["season"] < season)
            | ((history_games["season"] == season) & (history_games["week"] < week))
        ]
        prior_latest = (
            prior.sort_values(["season", "week"])
            .groupby("player_id")
            .tail(1)
            .set_index("player_id")
        )

        week_games = week_games[week_games["player_id"].isin(prior_latest.index)]
        if week_games.empty:
            continue

        stat_rows = prior_latest.loc[week_games["player_id"]].reset_index()

        opp_features = None
        if eval_matchup is not None:
            from .opponent import OPPONENT_FEATURES, _fill_neutral

            opp_cols = [c for c in OPPONENT_FEATURES if c in eval_matchup.columns]
            wk = eval_matchup[eval_matchup["week"] == int(week)]
            merged = week_games[["team", "position"]].merge(
                wk[["team", "position", *opp_cols]],
                on=["team", "position"], how="left",
            )
            opp_features = _fill_neutral(merged)[opp_cols].reset_index(drop=True)

        team_series = stat_rows["team"] if "team" in stat_rows.columns else stat_rows.get(
            "recent_team", pd.Series(["Unknown"] * len(stat_rows))
        )
        input_df = model_mod.build_input_rows(
            trained, stat_rows,
            positions=stat_rows[position_col].values,
            teams=team_series.values,
            opponent_features=opp_features,
        )
        predicted = model_mod.predict_batch(trained, input_df)

        # FanDuel points recomputed from the predicted stat components. For a
        # component-only model (no direct fanduel_fantasy_points target) this
        # IS the projection; for the standard model it's a comparison column.
        derived = component_fantasy_points(predicted).values
        if "fanduel_fantasy_points" in predicted.columns:
            headline = predicted["fanduel_fantasy_points"].values
        else:
            headline = derived

        # Same recent-form blend the Projector applies, so the backtest scores
        # what production actually serves (see blend.py)
        if blend_form:
            from . import blend as blend_mod

            form = blend_mod.recent_form_from_rows(stat_rows).values
            positions = week_games["position"].values
            form16 = _tier_form(prior, week_games["player_id"].values)
            headline = np.array([
                blend_mod.blend_value(h, f, p, form16=t)
                for h, f, p, t in zip(headline, form, positions, form16)
            ])
            from . import volume as volume_mod

            if volume_mod.ENABLED if volume_correction is None else volume_correction:
                headline = np.maximum(0.0, headline + _volume_adjust(
                    prior, week_games["player_id"].values, positions, season))
            slow = _slow_form(prior, week_games["player_id"].values)
            headline = np.array([blend_mod.add_slow_form(h, p, t, f)
                                 for h, p, t, f in zip(headline, positions, form16, slow)])

        week_result = pd.DataFrame({
            "player_id": week_games["player_id"].values,
            "player_name": week_games["player_display_name"].values
            if "player_display_name" in week_games.columns
            else week_games["player_name"].values,
            "position": week_games["position"].values,
            "season": season,
            "week": week,
            "predicted": headline,
            "derived": derived,
            "actual": week_games["fanduel_fantasy_points"].values,
        })
        if include_components:
            team_vals = (week_games["team"].values if "team" in week_games.columns
                         else stat_rows.get("team", stat_rows.get("recent_team")).values)
            week_result["team"] = team_vals
            for c in config.TARGET_COLS:
                if c != "fanduel_fantasy_points" and c in predicted.columns:
                    week_result[c] = predicted[c].values
        results.append(week_result)
        print(f"Week {int(week)}: predicted {len(week_result)} players")

    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)


def season_totals_from_backtest(results, min_weeks=8):
    """Collapse a weekly backtest to per-player season totals.

    Projected and actual are summed over the SAME player-weeks, so the two sides
    share a denominator and availability differences cancel — this measures
    ordering of scoring rate, not of durability.

    ``min_weeks`` keeps players with a real sample. Note the survivorship this
    introduces: a player is included on the strength of having played, which is
    itself an outcome. Treat the actual-side spreads as a directional reference,
    not a target.
    """
    if results.empty:
        return results
    g = (results.groupby(["player_id", "player_name", "position"], dropna=False)
         .agg(weeks=("week", "count"),
              proj_total=("predicted", "sum"),
              act_total=("actual", "sum"))
         .reset_index())
    return g[g["weeks"] >= min_weeks].copy()


# ---------------------------------------------------------------------------
# The top of the board: the players who actually score
# ---------------------------------------------------------------------------
#
# A backtest scores every player with a stat line that week, ~330 a week, and a
# quarter of them finish under one point. The board gets that tail right almost
# for free, so it pads MAE and correlation and dilutes any change whose effect
# lives among the players a lineup would use (2026-11-19: on 2021-25 boards the
# full pool reads MAE 4.32 / corr 0.63, the top slice 6.11 / 0.43).
#
# The slice is chosen BEFORE the game and independently of any arm being
# compared: each position's top N by trailing form. Ranking by one arm's own
# projection would hand the comparison to whichever arm chose the players, and
# ranking by the actual finish conditions on the outcome (it makes every board
# look like it under-projects by ~4 points). The sizes are a 12-team league's
# useful depth: 2 QB, 3 RB, 4 WR, 1.5 TE a team.

TOP_N = {"QB": 24, "RB": 36, "WR": 50, "TE": 18}


def trailing_form(history, results, n_games=5, points_col="fanduel_fantasy_points"):
    """Each result row's form going in: mean points over the player's last
    ``n_games`` regular-season games strictly before that week, across season
    boundaries. NaN for a player with no prior game. Aligned to ``results``.
    """
    h = regular_games(history)[["player_id", "season", "week", points_col]].dropna(
        subset=[points_col])
    h = h.drop_duplicates(["player_id", "season", "week"]).copy()
    h["_k"] = h["season"].astype(int) * 100 + h["week"].astype(int)
    h = h.sort_values(["player_id", "_k"])
    h["_form"] = (h.groupby("player_id")[points_col]
                  .transform(lambda s: s.rolling(n_games, min_periods=1).mean()))
    r = results[["player_id", "season", "week"]].copy()
    r["_k"] = r["season"].astype(int) * 100 + r["week"].astype(int) - 1   # strictly before
    r["_i"] = np.arange(len(r))
    out = pd.merge_asof(r.sort_values("_k"), h[["player_id", "_k", "_form"]].sort_values("_k"),
                        on="_k", by="player_id", direction="backward")
    return out.sort_values("_i")["_form"].to_numpy()


def top_slice(results, by, top_n=None):
    """Boolean mask: the top ``top_n[position]`` rows per season-week-position
    ranked by ``by`` (a column name or an array aligned to ``results``),
    highest first; NaN ranks last; ties broken by order. Positions missing from
    ``top_n`` are excluded."""
    top_n = TOP_N if top_n is None else top_n
    key = results[by] if isinstance(by, str) else pd.Series(np.asarray(by), index=results.index)
    frame = pd.DataFrame({"season": results["season"].values, "week": results["week"].values,
                          "position": results["position"].values,
                          "key": pd.to_numeric(key, errors="coerce").fillna(-np.inf).values},
                         index=results.index)
    rank = frame.groupby(["season", "week", "position"])["key"].rank(
        ascending=False, method="first")
    limit = frame["position"].map(top_n)
    return (rank <= limit).fillna(False).to_numpy()


def slice_metrics(results, mask=None, pred_col="predicted", actual_col="actual"):
    """MAE / bias / corr overall and by position, on the rows in ``mask``."""
    r = results if mask is None else results[np.asarray(mask)]

    def stats(g):
        err = g[pred_col] - g[actual_col]
        return pd.Series({"n": len(g), "mae": err.abs().mean(), "bias": err.mean(),
                          "corr": g[pred_col].corr(g[actual_col])})

    overall = stats(r).to_frame("ALL").T
    by_pos = r.groupby("position").apply(stats, include_groups=False)
    return pd.concat([overall, by_pos])


def _spearman(a, b):
    """Rank correlation without a scipy dependency."""
    if len(a) < 3:
        return float("nan")
    return pd.Series(a).rank().corr(pd.Series(b).rank())


def _spread_ratio(values, top, lower):
    """value at rank `top` divided by value at rank `lower`, descending."""
    s = pd.Series(values).sort_values(ascending=False).reset_index(drop=True)
    if len(s) < lower or s.iloc[lower - 1] <= 0:
        return float("nan")
    return s.iloc[top - 1] / s.iloc[lower - 1]


def backtest_season_board(dataset, season, *, epochs=60, n_seeds=None,
                          positions=None, min_games=8, schedule=None,
                          service=None, snap_share=None, share_blend=0.2,
                          shares=None, verbose=True):
    """Preseason-board backtest: build the full season board for ``season`` using
    ONLY data from before it, then score it against that season's real finishes.

    This is the harness the weekly backtest cannot be. Every volume mechanism —
    the depth-role multiplier, the availability model, the team-position budget,
    the share model — exists to handle a board built before a snap is played,
    where the model's inputs are a season stale and a depth-chart change is real
    new information. Scoring them in-season, with current-season usage already in
    the features, measures the wrong thing.

    Leakage: the model trains on seasons < ``season``; team grades come from
    ``ratings.preseason_prior(season - 1)`` rather than ``grades(season)``, which
    would blend in that season's own results; league average and the games model
    are both derived from season - 1. Rosters and depth charts for ``season`` ARE
    used — a real preseason board has them — which is mildly optimistic about
    final cuts and is the one place this harness knows more than August would.

    Returns a per-player frame with proj_total / act_total, restricted to players
    with at least ``min_games`` actual games. That restriction is survivorship:
    a player is included partly because he stayed healthy enough to play, so read
    the actual-side spreads as a reference rather than a target.
    """
    from . import ratings as ratings_mod
    from . import season as season_mod

    train_df = dataset[dataset["season"] < season]
    if train_df.empty:
        raise ValueError(f"No data before season {season} to train on")

    if service is None:
        from .service import ProjectionService

        if verbose:
            print(f"Training board model on seasons < {season}...")
        service = ProjectionService(dataset=train_df, epochs=epochs, n_seeds=n_seeds)

    # The preseason view of team strength: last season regressed toward the mean.
    grades = ratings_mod.preseason_prior(season - 1, schedule=schedule)

    if verbose:
        print(f"Assembling the {season} board from pre-{season} data...")
    weekly = season_mod.project_season(
        service, season, grades=grades, schedule=schedule, positions=positions,
        use_injuries=False, snap_share=snap_share,
    )
    if shares is not None:
        weekly = season_mod.assemble_season(
            service.project(season, 1, as_frame=True, use_injuries=False),
            season, grades=grades, schedule=schedule, shares=shares,
            share_blend=share_blend,
        )
    proj = season_mod.season_totals(weekly)

    played = regular_games(dataset[dataset["season"] == season])
    if positions:
        played = played[played["position"].isin(positions)]
    actual = (played.groupby("player_id")
              .agg(act_total=("fanduel_fantasy_points", "sum"),
                   act_games=("week", "count"))
              .reset_index())

    out = proj.merge(actual, on="player_id", how="inner")
    out = out[out["act_games"] >= min_games].copy()
    out = out.rename(columns={"proj_total": "proj_total"})
    if verbose:
        print(f"Scored {len(out)} players with >= {min_games} games")
    return out


def rank_metrics(results, min_weeks=8, positions=None, verbose=True, totals=None):
    """Ordering quality per position — what MAE structurally cannot see.

    MAE over ~180k player-weeks is dominated by low-usage players, and shrinking
    everyone toward the positional mean improves it. A board consumer uses only
    the within-position ORDER, so score that directly:

      * spearman   — rank correlation of projected vs actual season totals
      * top12/top24 — set overlap with the actual finish (fraction)
      * r_1_5, r_1_24 — spread of the projected board vs the actual one. A
        projection SHOULD be flatter than outcomes (the actual #1 is partly
        whoever got lucky), so these are diagnostic, not targets: a ratio far
        below the actual one means the elite tail is being compressed.

    Pass ``totals`` (from backtest_season_board) to score a season board
    directly instead of aggregating a weekly backtest.
    """
    if totals is None:
        totals = season_totals_from_backtest(results, min_weeks=min_weeks)
    if totals.empty:
        return pd.DataFrame()
    positions = positions or config.POSITIONS

    rows = []
    for pos in positions:
        s = totals[totals["position"] == pos]
        if len(s) < 5:
            continue
        by_proj = s.sort_values("proj_total", ascending=False)
        by_act = s.sort_values("act_total", ascending=False)
        row = {
            "position": pos,
            "n": len(s),
            "spearman": _spearman(s["proj_total"].values, s["act_total"].values),
        }
        for k in (12, 24):
            if len(s) >= k:
                overlap = len(set(by_proj.head(k)["player_id"])
                              & set(by_act.head(k)["player_id"])) / k
                row[f"top{k}"] = overlap
        for lower in (5, 24):
            row[f"r_1_{lower}_proj"] = _spread_ratio(s["proj_total"], 1, lower)
            row[f"r_1_{lower}_act"] = _spread_ratio(s["act_total"], 1, lower)
        rows.append(row)

    out = pd.DataFrame(rows)
    if verbose and not out.empty:
        print(f"\n=== RANK METRICS (season totals, players with >= {min_weeks} weeks) ===")
        print(out.round(3).to_string(index=False))
    return out


def summarize(results):
    """Summarize backtest results: MAE/RMSE/correlation overall & by position."""
    if results.empty:
        print("No backtest results to summarize")
        return pd.DataFrame()

    def stats(group):
        err = group["predicted"] - group["actual"]
        return pd.Series({
            "n": len(group),
            "mae": err.abs().mean(),
            "rmse": np.sqrt((err ** 2).mean()),
            "corr": group["predicted"].corr(group["actual"]),
            "mean_predicted": group["predicted"].mean(),
            "mean_actual": group["actual"].mean(),
        })

    overall = stats(results).to_frame("ALL").T
    by_position = results.groupby("position").apply(stats, include_groups=False)
    summary = pd.concat([overall, by_position]).round(2)

    print("\n=== BACKTEST SUMMARY (FanDuel points) ===")
    print(summary.to_string())

    weekly = results.groupby("week").apply(
        lambda g: (g["predicted"] - g["actual"]).abs().mean(), include_groups=False
    ).round(2)
    print("\nMAE by week:")
    print(weekly.to_string())

    return summary


# -- external projections -------------------------------------------------

# Column names used by common free projection sources (FantasyPros etc.)
NAME_COLUMN_CANDIDATES = ["player", "player_name", "name", "Player", "PLAYER", "Nickname"]
POINTS_COLUMN_CANDIDATES = ["fpts", "FPTS", "points", "proj", "projection",
                            "projected_points", "fanduel_fantasy_points", "MISC FPTS"]
WEEK_COLUMN_CANDIDATES = ["week", "Week", "WK"]


def _find_column(df, candidates, kind):
    for col in candidates:
        if col in df.columns:
            return col
    # case-insensitive fallback
    lower_map = {c.lower(): c for c in df.columns}
    for col in candidates:
        if col.lower() in lower_map:
            return lower_map[col.lower()]
    raise ValueError(
        f"Could not find a {kind} column in {list(df.columns)}. "
        f"Expected one of {candidates}; rename the column or pass it explicitly."
    )


def load_external_projections(path, name_col=None, points_col=None, week_col=None):
    """Load someone else's projections CSV into (name, week?, points) form.

    Column names are sniffed from common formats; override with the
    *_col arguments for anything unusual.
    """
    df = pd.read_csv(path)
    name_col = name_col or _find_column(df, NAME_COLUMN_CANDIDATES, "player name")
    points_col = points_col or _find_column(df, POINTS_COLUMN_CANDIDATES, "points")

    out = pd.DataFrame({
        "player_name": df[name_col].astype(str),
        "external_points": pd.to_numeric(df[points_col], errors="coerce"),
    })
    if week_col is None:
        try:
            week_col = _find_column(df, WEEK_COLUMN_CANDIDATES, "week")
        except ValueError:
            week_col = None
    if week_col:
        out["week"] = pd.to_numeric(df[week_col], errors="coerce")

    out["normalized_name"] = out["player_name"].apply(normalize_player_name)
    return out.dropna(subset=["external_points"])


def compare_to_external(ours, external, by_week=False):
    """Compare our projections to an external source (and actuals if present).

    Args:
        ours: DataFrame with player_name + a points column — either backtest
            results (predicted/actual) or a predictions CSV
            (fanduel_fantasy_points)
        external: DataFrame from load_external_projections
        by_week: also join on week (both frames need a week column)

    Returns the merged frame; prints agreement stats.
    """
    ours = ours.copy()
    if "predicted" not in ours.columns:
        points_col = _find_column(ours, POINTS_COLUMN_CANDIDATES, "points")
        ours = ours.rename(columns={points_col: "predicted"})
    ours["normalized_name"] = ours["player_name"].apply(normalize_player_name)

    join_cols = ["normalized_name"] + (["week"] if by_week else [])
    external_cols = join_cols + ["external_points"]
    merged = pd.merge(
        ours, external[external_cols].drop_duplicates(join_cols),
        on=join_cols, how="inner",
    )

    if merged.empty:
        print("No overlapping players between the two sources — check name formats.")
        return merged

    print(f"\n=== COMPARISON vs EXTERNAL ({len(merged)} matched player-rows, "
          f"{len(ours) - len(merged)} of ours unmatched) ===")

    diff = merged["predicted"] - merged["external_points"]
    print(f"Ours vs theirs:   MAE {diff.abs().mean():.2f}, "
          f"correlation {merged['predicted'].corr(merged['external_points']):.3f}, "
          f"mean diff {diff.mean():+.2f}")

    if "actual" in merged.columns:
        our_err = (merged["predicted"] - merged["actual"]).abs().mean()
        their_err = (merged["external_points"] - merged["actual"]).abs().mean()
        our_corr = merged["predicted"].corr(merged["actual"])
        their_corr = merged["external_points"].corr(merged["actual"])
        print(f"Ours vs actual:   MAE {our_err:.2f}, correlation {our_corr:.3f}")
        print(f"Theirs vs actual: MAE {their_err:.2f}, correlation {their_corr:.3f}")
        verdict = "ahead of" if our_err < their_err else "behind"
        print(f"-> We are {verdict} the external source by "
              f"{abs(our_err - their_err):.2f} MAE points")

    biggest = merged.assign(diff=diff.abs()).nlargest(10, "diff")
    print("\nBiggest disagreements:")
    for _, row in biggest.iterrows():
        print(f"  {row['player_name']:24s} ours {row['predicted']:5.1f} "
              f"vs theirs {row['external_points']:5.1f}")

    return merged


# -- quantile (floor / median / ceiling) backtest --------------------------

def _prior_latest(history_games, season, week):
    """Each player's latest game strictly before (season, week)."""
    prior = history_games[
        (history_games["season"] < season)
        | ((history_games["season"] == season) & (history_games["week"] < week))
    ]
    return (
        prior.sort_values(["season", "week"])
        .groupby("player_id").tail(1).set_index("player_id")
    )


def backtest_quantiles(dataset, season, quantiles=None, weeks=None, positions=None,
                       qmodel=None, epochs=100, min_season=config.TRAINING_MIN_SEASON,
                       n_seeds=None, trained=None):
    """Backtest floor/median/ceiling projections over a season (leakage-free).

    Trains a quantile model on seasons < ``season`` (unless one is supplied),
    then for each week predicts every player's quantiles from their latest prior
    game. Returns one row per player-week with the quantile columns + actual.

    ``trained``: the mean model. When given, the band is scaled by the same
    recent-form blend ratio production applies (predict.py), so the measured
    calibration is the calibration that ships. Without it you are measuring the
    raw quantile network, which is no longer what anyone sees.
    """
    from . import model as model_mod
    from . import quantiles as q_mod

    quantiles = list(quantiles or q_mod.DEFAULT_QUANTILES)
    qcols = [f"q{int(round(q * 100))}" for q in quantiles]
    positions = positions or config.POSITIONS

    if qmodel is None:
        train_df = dataset[dataset["season"] < season]
        if train_df.empty:
            raise ValueError(f"No data before season {season} to train on")
        print(f"Training quantile model {quantiles} on seasons < {season}...")
        qmodel, _ = q_mod.train_quantile_model(
            train_df, quantiles=quantiles, epochs=epochs, min_season=min_season,
            n_seeds=n_seeds,
        )

    history = features.prepare_prediction_base(dataset, min_season=min_season)
    position_col = "position_x" if "position_x" in history.columns else "position"

    season_games = regular_games(dataset[dataset["season"] == season])
    season_games = season_games[season_games["position"].isin(positions)]
    if weeks is None:
        weeks = sorted(season_games["week"].unique())

    history_games = regular_games(history)
    history_games = history_games[history_games["season"] >= season - 1]

    results = []
    for week in weeks:
        week_games = season_games[season_games["week"] == week]
        if week_games.empty:
            continue
        prior_latest = _prior_latest(history_games, season, week)
        week_games = week_games[week_games["player_id"].isin(prior_latest.index)]
        if week_games.empty:
            continue

        stat_rows = prior_latest.loc[week_games["player_id"]].reset_index()
        team_series = stat_rows["team"] if "team" in stat_rows.columns else pd.Series(
            ["Unknown"] * len(stat_rows)
        )
        input_df = model_mod.build_input_rows(
            qmodel, stat_rows, positions=stat_rows[position_col].values,
            teams=team_series.values,
        )
        qpreds = q_mod.predict_quantiles(qmodel, input_df)

        # Production scales the whole band by the same ratio the recent-form
        # blend applied to the point projection (predict.py), so measure the
        # band that actually ships, not the raw quantile net's.
        if trained is not None:
            from . import blend as blend_mod

            mean_input = model_mod.build_input_rows(
                trained, stat_rows, positions=stat_rows[position_col].values,
                teams=team_series.values,
            )
            base = model_mod.predict_batch(trained, mean_input)["fanduel_fantasy_points"].values
            form = blend_mod.recent_form_from_rows(stat_rows).values
            positions_arr = week_games["position"].values
            prior = history_games[
                (history_games["season"] < season)
                | ((history_games["season"] == season) & (history_games["week"] < week))
            ]
            form16 = _tier_form(prior, week_games["player_id"].values)
            blended = np.array([
                blend_mod.blend_value(b, f, p, form16=t)
                for b, f, p, t in zip(base, form, positions_arr, form16)
            ])
            ratios = np.divide(blended, base, out=np.ones_like(blended, dtype=float),
                               where=np.asarray(base) != 0)
            for c in qcols:
                qpreds[c] = qpreds[c].values * ratios

        name_col = "player_display_name" if "player_display_name" in week_games.columns else "player_name"
        week_result = pd.DataFrame({
            "player_id": week_games["player_id"].values,
            "player_name": week_games[name_col].values,
            "position": week_games["position"].values,
            "season": season, "week": week,
            "actual": week_games["fanduel_fantasy_points"].values,
        })
        for c in qcols:
            week_result[c] = qpreds[c].values
        results.append(week_result)
        print(f"Week {int(week)}: quantiles for {len(week_result)} players")

    if not results:
        return pd.DataFrame()
    return pd.concat(results, ignore_index=True)


def summarize_quantiles(results, quantiles=None):
    """Calibration report: are the quantiles honest, and how wide is the band?"""
    from . import quantiles as q_mod

    if results.empty:
        print("No quantile results to summarize")
        return pd.DataFrame()

    quantiles = list(quantiles or q_mod.DEFAULT_QUANTILES)
    qcols = [f"q{int(round(q * 100))}" for q in quantiles]
    floor_c, ceil_c = qcols[0], qcols[-1]
    median_c = "q50" if "q50" in qcols else qcols[len(qcols) // 2]

    print("\n=== QUANTILE CALIBRATION (season backtest) ===")
    print(f"{'pred':>6} {'target':>7} {'empirical P(actual<=pred)':>28}")
    for q, c in zip(quantiles, qcols):
        emp = (results["actual"] <= results[c]).mean()
        flag = "" if abs(emp - q) <= 0.03 else "  <-- off"
        print(f"{c:>6} {q:>7.2f} {emp:>28.3f}{flag}")

    within = ((results["actual"] >= results[floor_c]) & (results["actual"] <= results[ceil_c])).mean()
    width = (results[ceil_c] - results[floor_c]).mean()
    merr = results[median_c] - results["actual"]
    target_cov = quantiles[-1] - quantiles[0]
    print(f"\nInterval [{floor_c},{ceil_c}] covers {within:.1%} of actuals "
          f"(target {target_cov:.0%}); mean width {width:.1f} pts")
    print(f"Median ({median_c}) vs actual: MAE {merr.abs().mean():.2f}, bias {merr.mean():+.2f}")

    def pos_stats(g):
        return pd.Series({
            "n": len(g),
            "interval_cov": ((g["actual"] >= g[floor_c]) & (g["actual"] <= g[ceil_c])).mean(),
            "median_mae": (g[median_c] - g["actual"]).abs().mean(),
            "mean_floor": g[floor_c].mean(),
            "mean_ceiling": g[ceil_c].mean(),
            "mean_actual": g["actual"].mean(),
        })

    print("\nBy position:")
    print(results.groupby("position").apply(pos_stats, include_groups=False).round(2).to_string())
    return results
