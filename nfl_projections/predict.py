"""Weekly projection engine.

The Projector ties together the historical dataset, the trained network,
current rosters/depth charts, and (optionally) live injury data, and produces
per-player projections for a given week.

    projector = Projector(dataset_df, trained_model, season=2025, week=13)
    results = projector.run()                          # every position
    results = projector.run(positions=["RB"])          # one position
    one = projector.predict_player("Bijan Robinson")   # single player
"""

import logging
import os

import pandas as pd

from . import config, features
from .injuries import integrate_injuries_detailed
from .utils import normalize_player_name, regular_games, to_pandas

logger = logging.getLogger(__name__)

TEAM_COLUMNS = ["team", "team_abbr", "club_code", "recent_team"]


def _extract_team(row):
    """Pull a team abbreviation out of a roster row, whatever it's called."""
    for col in TEAM_COLUMNS:
        if col in row.index:
            val = row[col]
            if val is not None and not pd.isna(val):
                return str(val)
    return "Unknown"


def current_depth_chart(depth_charts, as_of=None):
    """Reduce nflverse's snapshot-format depth charts to the one chart in force.

    From 2025 nflverse publishes depth charts as dated league-wide ESPN snapshots
    (``dt``, roughly one a day from spring on) rather than one chart per week.
    Read as-is that is a hundred-plus charts stacked on each other, and the
    per-player role map keeps whichever row it meets last — the rows run newest
    first, so the OLDEST. On 2026-09-14 that gave 252 of 574 offensive players a
    months-stale rank or team.

    Keeps the latest snapshot taken on or before ``as_of`` (a date; default: the
    latest there is), so a past week never reads a chart from after it. Frames
    without ``dt`` — the older weekly charts, the ESPN roster sync — pass through.
    """
    if depth_charts is None or "dt" not in depth_charts.columns or depth_charts.empty:
        return depth_charts
    stamp = pd.to_datetime(depth_charts["dt"], utc=True, errors="coerce")
    keep = stamp.notna()
    if as_of is not None:
        cutoff = pd.Timestamp(as_of)
        cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")
        keep &= stamp < cutoff.normalize() + pd.Timedelta(days=1)
    if not keep.any():
        return depth_charts.iloc[0:0]
    return depth_charts[stamp == stamp[keep].max()].reset_index(drop=True)


def depth_chart_stamp(depth_charts):
    """ISO stamp of the depth-chart snapshot in force, or None for a frame
    without one. Recorded with the projection: nflverse republishes the chart
    roughly daily, so which snapshot a board read is the difference between
    starting the quarterback who is playing and the one who is not."""
    cols = getattr(depth_charts, "columns", [])
    if depth_charts is None or "dt" not in cols or depth_charts.empty:
        return None
    stamp = pd.to_datetime(depth_charts["dt"], utc=True, errors="coerce").max()
    return None if pd.isna(stamp) else stamp.isoformat()


def week_start_date(season, week, schedule=None):
    """First gameday of a regular-season week, or None if the schedule can't say."""
    try:
        if schedule is None:
            import nflreadpy as nfl

            schedule = to_pandas(nfl.load_schedules(seasons=[season]))
        games = schedule[(schedule["season"] == season) & (schedule["week"] == week)]
        days = pd.to_datetime(games["gameday"], errors="coerce").dropna()
        return days.min().date() if not days.empty else None
    except Exception as exc:
        logger.warning("No schedule for %s week %s (%s); using the latest depth chart",
                       season, week, exc)
        return None


class DepthChartAnalyzer:
    """Current depth chart roles: starter / backup / deep_backup per player."""

    OFFENSIVE_POSITIONS = ["QB", "RB", "WR", "TE", "FB"]

    def __init__(self, depth_chart_data):
        self.depth_charts = current_depth_chart(depth_chart_data)
        self._process_depth_charts()

    def _process_depth_charts(self):
        self.offensive_depth = self.depth_charts[
            self.depth_charts["pos_abb"].isin(self.OFFENSIVE_POSITIONS)
        ].copy()
        self.offensive_depth["depth_role"] = self.offensive_depth["pos_rank"].apply(
            lambda x: "starter" if x == 1 else "backup" if x == 2 else "deep_backup"
        )

        self.team_position_depth = {}
        for (team, position), group in self.offensive_depth.groupby(["team", "pos_abb"]):
            sorted_group = group.sort_values("pos_rank")
            self.team_position_depth[(team, position)] = {
                "total_players": len(sorted_group),
                "starter": sorted_group.iloc[0]["player_name"] if len(sorted_group) > 0 else None,
                "backup": sorted_group.iloc[1]["player_name"] if len(sorted_group) > 1 else None,
            }

        # Three keys onto one role. The id is the one that cannot be wrong;
        # names are only for frames without one (the ESPN preseason path). Until
        # 2026-11-13 this was keyed by display name alone, and nflverse's depth
        # chart carries suffixes the roster does not ("James Cook III" vs "James
        # Cook"): 14 skill players a week missed their row, fell to the unknown
        # rank, and were discounted as backups -- Cook, BUF's RB1, at x0.55 all
        # season, Kyle Pitts at x0.30. The name fallback also handed Bijan
        # Robinson's RB1 rank to his teammate Brian Robinson.
        self.player_roles = {}
        self.roles_by_id = {}
        self.roles_by_norm = {}
        for _, row in self.offensive_depth.iterrows():
            if not isinstance(row["player_name"], str):
                continue
            pid = row.get("gsis_id")
            info = {
                "team": row["team"],
                "position": row["pos_abb"],
                "depth_rank": row["pos_rank"],
                "role": row["depth_role"],
                "player_id": pid if isinstance(pid, str) and pid else None,
            }
            self.player_roles[row["player_name"]] = info
            if info["player_id"]:
                self.roles_by_id[info["player_id"]] = info
            self.roles_by_norm.setdefault(
                normalize_player_name(row["player_name"]), []).append(info)
        logger.info("Processed depth charts: %d offensive players", len(self.offensive_depth))

    def get_player_role(self, player_name, team=None, player_id=None):
        """Depth role for a player: by id, then by suffix-free name on his team.

        With ``team``, only that team's chart counts: the name fallback otherwise
        lends one team's rank to a namesake on another (NO's Travis Etienne read
        CAR's RB4 slot, his brother Trevor's). A name never bridges two different
        known ids, which is what kept Brian Robinson on Bijan's line.
        """
        def known(v):
            return isinstance(v, str) and v not in ("", "UNK", "Unknown")

        def on_team(role_info):
            return not known(team) or role_info["team"] == team

        def same_player(role_info):
            other = role_info.get("player_id")
            return not (known(player_id) and known(other) and other != player_id)

        if known(player_id):
            hit = self.roles_by_id.get(player_id)
            if hit and on_team(hit):
                return hit
        exact = self.player_roles.get(player_name)
        if exact and on_team(exact) and same_player(exact):
            return exact
        norm = normalize_player_name(player_name)
        same = [r for r in self.roles_by_norm.get(norm, ()) if on_team(r) and same_player(r)]
        if len(same) == 1:
            return same[0]
        # Last resort, a nickname ("Drew" Ogletree): same last name, first name
        # a prefix or initial match -- and only when exactly one row qualifies.
        loose = [r for depth_name, r in self.player_roles.items()
                 if on_team(r) and same_player(r)
                 and self._names_similar(norm, normalize_player_name(depth_name))]
        return loose[0] if len(loose) == 1 else None

    def get_team_competition(self, team, position):
        info = self.team_position_depth.get((team, position))
        if not info:
            return None
        total = info["total_players"]
        return {
            **info,
            "competition_level": "high" if total >= 4 else "medium" if total >= 3 else "low",
        }

    def analyze_rookie_opportunity(self, player_name, team, position, player_id=None):
        """Rate a rookie's opportunity from where they sit on the depth chart."""
        team_depth = self.get_team_competition(team, position)
        player_role = self.get_player_role(player_name, team, player_id)

        if not team_depth:
            return {"opportunity": "unknown", "context": "No team depth chart data"}
        if not player_role:
            return {"opportunity": "low", "context": f"Not found on {team} depth chart"}

        analysis = {
            "depth_rank": player_role["depth_rank"],
            "role": player_role["role"],
            "team_depth": team_depth["total_players"],
            "competition_level": team_depth["competition_level"],
        }
        if player_role["role"] == "starter":
            analysis.update(opportunity="high",
                            context=f"Listed as starter on {team} depth chart")
        elif player_role["role"] == "backup" and position == "RB":
            analysis.update(opportunity="medium",
                            context="Backup RB, could see rotation work")
        elif player_role["role"] == "backup":
            analysis.update(
                opportunity="low",
                context=f"Backup behind {team_depth.get('starter', 'established starter')}",
            )
        else:
            analysis.update(opportunity="very_low", context="Deep on depth chart")
        return analysis

    @staticmethod
    def _names_similar(name1, name2):
        if not isinstance(name1, str) or not isinstance(name2, str):
            return False
        parts1, parts2 = name1.lower().split(), name2.lower().split()
        if len(parts1) >= 2 and len(parts2) >= 2:
            return parts1[-1] == parts2[-1] and (
                parts1[0] == parts2[0] or parts1[0][0] == parts2[0][0]
            )
        return False


class InjuryStatusAnalyzer:
    """Answer injury questions about players, with fuzzy name matching."""

    def __init__(self, injury_overrides, backup_situations):
        self.injury_overrides = injury_overrides
        self.backup_situations = backup_situations
        self.injury_by_normalized = {
            self._normalize_name(name): (name, info)
            for name, info in injury_overrides.items()
        }
        self.backup_by_normalized = {
            self._normalize_name(name): (name, info)
            for name, info in backup_situations.items()
        }
        self.injury_by_id = {
            str(info["player_id"]): info for info in injury_overrides.values()
            if info.get("player_id")
        }

    @staticmethod
    def _normalize_name(name):
        if not name:
            return ""
        name_clean = name.lower().strip()
        for suffix in [" jr.", " sr.", " iii", " ii", " iv", " jr", " sr"]:
            name_clean = name_clean.replace(suffix, "")
        return " ".join(name_clean.split())

    @staticmethod
    def _same_player(info, team=None, player_id=None):
        """Whether a NAME match can be this player: not when the IDs differ, and
        not when the teams do. Across the league names collide — IND's D.J.
        Montgomery, on the reserve list, zeroed out HOU's David Montgomery the
        week after he scored 28 — so a name only counts inside its own team."""
        def known(v):
            return v is not None and not pd.isna(v) and str(v) not in ("", "UNK", "Unknown")

        other_id = info.get("player_id")
        if known(player_id) and known(other_id) and str(other_id) != str(player_id):
            return False
        other_team = info.get("team")
        return not known(team) or not known(other_team) or other_team == team

    def _name_matches(self, player_name):
        """Candidate entries for a name, best match first."""
        if player_name in self.injury_overrides:
            yield self.injury_overrides[player_name]
        if player_name in self.backup_situations:
            yield self.backup_situations[player_name]

        normalized = self._normalize_name(player_name)
        for lookup in (self.injury_by_normalized, self.backup_by_normalized):
            if normalized in lookup:
                yield lookup[normalized][1]

        # Last resort: last name + first initial
        last_name = normalized.split()[-1] if normalized else ""
        if last_name and len(last_name) > 3:
            for lookup in (self.injury_by_normalized, self.backup_by_normalized):
                for norm_key, (_, info) in lookup.items():
                    if norm_key.endswith(last_name) and normalized[0] == norm_key[0]:
                        yield info

    def check_player_status(self, player_name, team=None, player_id=None):
        if player_id is not None and not pd.isna(player_id) and str(player_id) in self.injury_by_id:
            return self.injury_by_id[str(player_id)]
        for info in self._name_matches(player_name):
            if self._same_player(info, team, player_id):
                return info
        return None

    def should_zero_out_player(self, player_name, team=None, player_id=None):
        status_info = self.check_player_status(player_name, team, player_id)
        if status_info and "status" in status_info:
            return status_info["status"] in ["OUT", "DOUBTFUL"]
        return False

    def should_boost_backup(self, player_name, team=None, player_id=None):
        if player_id is not None and not pd.isna(player_id) and str(player_id):
            for info in self.backup_situations.values():
                if str(info.get("player_id") or "") == str(player_id):
                    return self._same_player(info, team, player_id)
        info = self.backup_situations.get(player_name)
        if info is None:
            match = self.backup_by_normalized.get(self._normalize_name(player_name))
            info = match[1] if match else None
        return info is not None and self._same_player(info, team, player_id)

    def get_adjustment_info(self, player_name, team=None, player_id=None):
        status_info = self.check_player_status(player_name, team, player_id)
        if not status_info:
            return None
        if self.should_zero_out_player(player_name, team, player_id):
            return {
                "type": "injury_zero",
                "reason": f"OUT due to {status_info.get('reason', 'injury')}",
                "original_role": "injured_starter",
            }
        if self.should_boost_backup(player_name, team):
            return {
                "type": "backup_boost",
                "reason": status_info.get("reason", "replacing injured starter"),
                "replacing": status_info.get("replacing"),
                "original_role": "backup_now_starting",
            }
        return None


def projectable_status(status, roster_week, week):
    """Whether a roster row's status lets the player onto this week's board.

    Active players, yes; practice squad, cut, exempt and the like, no. INA is
    the exception once it is stale: it is a gameday designation for the week the
    row belongs to, and nflverse keeps serving last week's rows until the next
    week's are posted, so a Wednesday run for week 2 would otherwise drop
    everyone who sat out week 1 — Tua, Bowers, Kamara. Whether they play THIS
    week is the injury report's call, not a stale gameday list's.
    """
    if status == "ACT":
        return True
    roster_week = pd.to_numeric(roster_week, errors="coerce")
    return bool(status == "INA" and pd.notna(roster_week) and roster_week < week)


def _pick_tier(pick):
    """Draft-capital label for a pick number (None/0 = undrafted)."""
    if not pick or pick <= 0:
        return "undrafted"
    if pick <= 10:
        return "elite"
    if pick <= 32:
        return "high"
    if pick <= 64:
        return "medium"
    if pick <= 100:
        return "late"
    return "very_late"


class RookiePredictor:
    """Baseline projections for rookies with no NFL games, scaled by draft
    capital and depth chart opportunity. Off by default (Projector's
    rookie_fallback flag) to match prior behavior."""

    def __init__(self, historical_df, depth_analyzer, current_season):
        self.historical_df = historical_df
        self.depth_analyzer = depth_analyzer
        self.current_season = current_season
        self.draft_data = self._load_draft_data()
        self.rookie_baselines = self._calculate_baselines()
        # Draft-capital prior (measured win over the old multiplier heuristic;
        # EXPERIMENTS.md). Fit on rookies drafted strictly before this season.
        self.rookie_prior = self._fit_prior()

    def _fit_prior(self):
        from .rookies import RookiePrior
        try:
            return RookiePrior.fit(max_year=self.current_season - 1)
        except Exception as e:
            logger.warning("Could not fit rookie draft-capital prior: %s", e)
            return None

    def _load_draft_data(self):
        import nflreadpy as nfl

        try:
            draft_data = to_pandas(nfl.load_draft_picks(seasons=[self.current_season]))
            logger.info("Loaded %d draft picks for %s", len(draft_data), self.current_season)
            return draft_data
        except Exception as e:
            logger.warning("Could not load draft data: %s", e)
            return pd.DataFrame()

    def _calculate_baselines(self):
        """Average rookie-season production by position across history."""
        first_seasons = self.historical_df.groupby("player_id")["season"].min()

        rookie_frames = []
        for player_id, first_season in first_seasons.items():
            games = self.historical_df[
                (self.historical_df["player_id"] == player_id)
                & (self.historical_df["season"] == first_season)
                & (self.historical_df["week"] != "AVG")
            ]
            if len(games) >= 3:
                rookie_frames.append(games)
        if not rookie_frames:
            return {}

        all_rookies = pd.concat(rookie_frames)
        baselines = {}
        for pos in config.POSITIONS:
            pos_rookies = all_rookies[all_rookies["position"] == pos]
            if len(pos_rookies) > 20:
                baselines[pos] = {
                    "avg_fppg": pos_rookies["fanduel_fantasy_points"].mean(),
                    "avg_snaps": pos_rookies["offensive_snap_pct"].mean(),
                    "sample_size": len(pos_rookies),
                }
        return baselines

    def get_draft_info(self, player_name, player_id=None):
        """Draft slot by gsis id, then by suffix-free exact name.

        Was a lower-case exact match falling back to an unanchored regex
        ``contains`` -- "James Cook" found any longer name holding it, and a
        suffix on either side ("Kyle Pitts Sr.") missed the exact one.
        """
        if self.draft_data.empty:
            return None
        matches = self.draft_data.iloc[0:0]
        if (isinstance(player_id, str) and player_id
                and "gsis_id" in self.draft_data.columns):
            matches = self.draft_data[self.draft_data["gsis_id"] == player_id]
        if matches.empty:
            norm = normalize_player_name(player_name)
            matches = self.draft_data[
                self.draft_data["pfr_player_name"].map(normalize_player_name) == norm]
            if len(matches) > 1 and "season" in self.draft_data.columns:
                matches = matches.sort_values("season", ascending=False)
        if matches.empty:
            return None
        draft_info = matches.iloc[0]
        return {
            "draft_position": int(draft_info["pick"]),
            "round": int(draft_info["round"]),
            "team": draft_info["team"],
        }

    def predict_rookie(self, player_name, position, team, player_id=None):
        draft_info = self.get_draft_info(player_name, player_id)

        # Preferred path: calibrated draft-capital prior (pick -> expected PPG +
        # floor/ceiling + component estimates). Falls back to the legacy multiplier
        # heuristic below only when the prior is unavailable for this position.
        if self.rookie_prior is not None:
            pick = draft_info["draft_position"] if draft_info else None
            projected = self.rookie_prior.project(position, pick)
            if projected is not None:
                projected["draft_tier"] = _pick_tier(pick)
                return projected

        baseline = self.rookie_baselines.get(position)
        if not baseline:
            return None
        base_points = baseline["avg_fppg"]

        if draft_info:
            pick = draft_info["draft_position"]
            if pick <= 10:
                draft_multiplier, tier = 1.6, "elite"
            elif pick <= 32:
                draft_multiplier, tier = 1.3, "high"
            elif pick <= 64:
                draft_multiplier, tier = 1.0, "medium"
            elif pick <= 100:
                draft_multiplier, tier = 0.8, "late"
            else:
                draft_multiplier, tier = 0.6, "very_late"
        else:
            draft_multiplier, tier = 0.4, "undrafted"

        opportunity = self.depth_analyzer.analyze_rookie_opportunity(
            player_name, team, position, player_id
        )
        depth_multiplier = {
            "high": 1.5, "medium": 0.8, "low": 0.3,
        }.get(opportunity["opportunity"], 0.1)

        if position == "QB":
            position_multiplier = 1.0 if opportunity["opportunity"] == "high" else 0.2
        elif position == "RB":
            position_multiplier = 1.2
        elif position in ["WR", "TE"]:
            position_multiplier = 1.0 if tier in ["elite", "high"] else 0.7
        else:
            position_multiplier = 1.0

        final_points = base_points * draft_multiplier * depth_multiplier * position_multiplier
        final_points = max(1.0, min(25.0, final_points))

        return {
            "fanduel_fantasy_points": round(final_points, 1),
            "prediction_type": "rookie",
            "draft_tier": tier,
        }


def dedupe_rosters(rosters):
    """One row per player, keeping the most recent week's roster entry."""
    rosters = rosters.copy()
    if "player_name" not in rosters.columns and "full_name" in rosters.columns:
        rosters["player_name"] = rosters["full_name"]
    # One row per PLAYER, which is an id: two players can share a name (two
    # Justin Jeffersons in 2026) and one player can carry two spellings.
    key = "gsis_id" if "gsis_id" in rosters.columns else (
        "player_id" if "player_id" in rosters.columns else "player_name")
    ids = rosters[key].where(rosters[key].notna() & (rosters[key].astype(str) != ""),
                             "name:" + rosters["player_name"].astype(str))
    if ids.duplicated().any():
        order = ["week"] if "week" in rosters.columns else []
        rosters = (rosters.assign(_key=ids)
                   .sort_values(["_key", *order], ascending=[True] + [False] * len(order))
                   .drop_duplicates(subset=["_key"], keep="first")
                   .drop(columns="_key"))
    return rosters


class Projector:
    """Generate weekly projections for players.

    Args:
        dataset: historical dataset DataFrame (from dataset.build_dataset/load_dataset)
        trained: model.TrainedModel
        season: season to project (e.g. 2025)
        week: week to project
        use_injuries: fetch Sportradar injuries and zero out OUT players
        rookie_fallback: give baseline projections to rookies with no games
        rosters / depth_charts: pass pre-loaded frames (mainly for tests);
            loaded from nflreadpy when omitted
        blend_form: blend each projection with the player's trailing-5 scoring
            form (see blend.py). On by default — measured to improve per-game
            MAE, cross-player ranking and spread at the same time. Pass False
            for the raw network output.
    """

    def __init__(self, dataset, trained, season, week,
                 use_injuries=True, rookie_fallback=False,
                 rosters=None, depth_charts=None, schedule=None,
                 injury_source="nflverse", scheme_form=None, include_coarse=True,
                 quantile_model=None, blend_form=True):
        self.trained = trained
        self.quantile_model = quantile_model
        self.season = season
        self.week = week
        self.blend_form = blend_form
        self._preseason = None  # resolved lazily from the history

        if rosters is None or depth_charts is None:
            import nflreadpy as nfl

            if rosters is None:
                rosters = to_pandas(nfl.load_rosters_weekly(seasons=[season]))
            if depth_charts is None:
                depth_charts = to_pandas(nfl.load_depth_charts(seasons=[season]))
        if depth_charts is not None and "dt" in depth_charts.columns:
            # The chart as it stood going into this week — also what the injury
            # backup lookup below reads, so both see the same depth order.
            depth_charts = current_depth_chart(
                depth_charts, as_of=week_start_date(season, week, schedule))

        self.rosters = dedupe_rosters(rosters)
        # Who is out, by (team, position) -> depth ranks. Built lazily on the
        # first projection of the week; see _out_ranks.
        self._out_rank_cache = None
        self.depth_charts = depth_charts
        self.depth_analyzer = DepthChartAnalyzer(depth_charts)

        # Opponent-defense features, only when the model was trained with them
        from .opponent import OPPONENT_FEATURES

        self.week_features = None
        if any(c in OPPONENT_FEATURES for c in trained.numerical_features):
            from . import opponent

            schedule_map = opponent.build_schedule_map([season], schedule=schedule)
            matchup_table = opponent.build_matchup_table(
                dataset, schedule_map, scheme_form=scheme_form,
                include_coarse=include_coarse,
            )
            self.week_features = opponent.lookup_week_features(matchup_table, season, week)
            print(f"Loaded opponent matchup features for {len(self.week_features)} "
                  f"team-position slots in week {week}")

        if use_injuries:
            overrides, backups, injury_provenance = integrate_injuries_detailed(
                week=week, roster_data=self.rosters,
                depth_charts=depth_charts, season=season, source=injury_source,
                schedule=schedule,
            )
        else:
            overrides, backups = {}, {}
            injury_provenance = {"source": "disabled", "season": season, "week": week}
        self.injury_analyzer = InjuryStatusAnalyzer(overrides, backups)

        # What this projection was allowed to see. The numbers themselves never
        # say: a week with no injury report and a week where everyone is healthy
        # produce the same board, and the snapshot a depth chart came from is
        # gone the moment the next one is published. Recorded here so a board
        # stays readable back weeks later instead of being re-litigated from
        # memory.
        self.provenance = {
            "injuries": injury_provenance,
            "depth_chart_as_of": depth_chart_stamp(depth_charts),
            "depth_chart_rows": 0 if depth_charts is None else int(len(depth_charts)),
            "roster_rows": int(len(self.rosters)),
        }

        # History table with derived features for latest-game lookups
        print("Preparing player history features...")
        self.history = features.prepare_prediction_base(dataset)
        # Normalised join key, computed once. Player lookups used to be a
        # substring match on the raw name, which silently mislabelled every
        # veteran whose roster name carries a suffix: nflverse stores "Travis
        # Etienne" while the roster says "Travis Etienne Jr.", and
        # "Travis Etienne".contains("Travis Etienne Jr.") is False — so his
        # entire history vanished and he was projected off the rookie prior.
        # See _player_history.
        self.history["_norm_name"] = self.history["player_display_name"].apply(
            normalize_player_name
        )

        self.rookie_predictor = (
            RookiePredictor(self.history, self.depth_analyzer, season)
            if rookie_fallback else None
        )

    def _player_history(self, player_name, player_id=""):
        """Every historical row for one player.

        Matches on ``player_id`` first and falls back to the normalised name,
        which is the whole point of this method existing.

        The old lookup was ``history[name].str.contains(player_name)`` — an
        unanchored regex substring match, in the wrong direction. nflverse
        strips generational suffixes ("Travis Etienne", "Kyle Pitts", "Michael
        Pittman") while rosters keep them ("Travis Etienne Jr."), so asking
        whether the stored name *contains* the roster name failed for exactly
        those players. Their history came back empty, they fell through to the
        rookie prior, and a 1,600-yard back was projected for 19 rushing yards.

        Two lesser faults went with it: the pattern was interpreted as a regex,
        so "A.J. Brown" matched any character where the dots are; and a
        substring match let a short name collide with a longer one. Exact
        matching on a normalised key fixes all three.
        """
        if player_id and not pd.isna(player_id):
            by_id = self.history[self.history["player_id"] == player_id]
            if not by_id.empty:
                return by_id
        return self.history[self.history["_norm_name"] == normalize_player_name(player_name)]

    def _opponent_features(self, team, position):
        """One-row DataFrame of upcoming-opponent features, or None if the model
        doesn't use them / the team has no game this week (neutral fallback)."""
        if self.week_features is None:
            return None
        from .opponent import NEUTRAL_VALUES, OPPONENT_FEATURES

        opp_cols = [c for c in OPPONENT_FEATURES if c in self.week_features.columns]
        try:
            row = self.week_features.loc[(team, position)]
            if isinstance(row, pd.DataFrame):  # duplicate key: take first
                row = row.iloc[0]
            return pd.DataFrame([row[opp_cols].to_dict()])
        except KeyError:
            return pd.DataFrame([{c: NEUTRAL_VALUES[c] for c in opp_cols}])

    # -- single player ----------------------------------------------------

    def predict_player(self, player_name):
        """Project one player. Returns a dict of stats or None."""
        # Exact on the suffix-free name; an unanchored regex here found any
        # longer name containing this one.
        matches = self.rosters[
            self.rosters["player_name"].map(normalize_player_name)
            == normalize_player_name(player_name)
        ]
        if matches.empty:
            logger.info("%s not found on any roster", player_name)
            return None
        return self._predict_roster_row(matches.iloc[0])

    def _is_preseason(self):
        """True when the season being projected has no games in the history —
        a preseason board (e.g. projecting 2026 off 2025 data). Those blend
        against the prior season's average rather than its last five games."""
        if self._preseason is None:
            seasons = pd.to_numeric(self.history.get("season"), errors="coerce")
            self._preseason = bool(seasons.notna().any()
                                   and (seasons == self.season).sum() == 0)
        return self._preseason

    def _apply_rookie_role(self, pred, player_name, position, team, player_id=None):
        """Give a draft-capital projection the same depth-rank discount a veteran's
        gets (in place).

        The prior is fit on rookies who played, so it is a starter's rate; veterans
        are scaled by depth rank in _predict_roster_row and rookies were not. The
        preseason board hid it under the season availability weight. In season
        there is none, and the 2026 week 2 dry run put inactive rookie QB3s at 6-11
        points — Ty Simpson at 11.2 behind Stafford.
        """
        from . import roles

        depth_role = self.depth_analyzer.get_player_role(player_name, team, player_id)
        mult = roles.per_game_role_multiplier(
            position, depth_role["depth_rank"] if depth_role else None)
        if mult >= 1.0:
            return
        for key in ("fanduel_fantasy_points", "floor", "projection_median", "ceiling",
                    *roles.ROLE_SCALED_COMPONENTS):
            if isinstance(pred.get(key), (int, float)):
                pred[key] = round(pred[key] * mult, 2)

    def _apply_new_starter(self, pred, player_name, position, team, player_id, games):
        """starters.py for a rookie with too few games to reach the model (in place)."""
        from . import roles, starters

        role = self.depth_analyzer.get_player_role(player_name, team, player_id)
        if not role or position != "QB" or self._is_preseason():
            return
        rank = roles.effective_rank(role["depth_rank"], self._out_ranks(team, position))
        weight = starters.pull(position, rank, games)
        starters.apply(pred, weight)
        for key in starters.NEW_STARTER_LINE if weight else ():
            if isinstance(pred.get(key), float):
                pred[key] = round(pred[key], 2)

    def _out_ranks(self, team, position):
        """Depth ranks at (team, position) whose player will not play this week.

        Built once for the week and cached, because it needs a pass over the
        whole roster and is then asked for on every player. An empty tuple means
        nobody is out, which is the common case and costs one dict lookup.
        """
        if self._out_rank_cache is None:
            self._out_rank_cache = self._build_out_ranks()
        return self._out_rank_cache.get((team, position), ())

    def _build_out_ranks(self):
        """Scan the roster once for players who are out, and note where they sat."""
        out = {}
        roster = getattr(self, "rosters", None)
        if roster is None or not len(roster):
            return out
        for _, player in roster.iterrows():
            name = player.get("player_name")
            position = player.get("position")
            if not name or position not in config.POSITIONS:
                continue
            team = _extract_team(player)
            player_id = player.get("player_id", player.get("gsis_id", "")) or ""
            absent = self.injury_analyzer.should_zero_out_player(name, team, player_id)
            if not absent and not projectable_status(player.get("status"),
                                                    player.get("week"), self.week):
                # off the active roster, and not an elevated fill-in
                absent = not self.injury_analyzer.should_boost_backup(name, team, player_id)
            if not absent:
                continue
            role = self.depth_analyzer.get_player_role(name, team, player_id)
            if role and role.get("depth_rank") is not None:
                out.setdefault((team, position), []).append(role["depth_rank"])
        return {k: tuple(v) for k, v in out.items()}

    def _predict_roster_row(self, player_info):
        from . import model as model_mod

        player_name = player_info["player_name"]
        position = player_info["position"]
        team = _extract_team(player_info)
        player_id = player_info.get("player_id", player_info.get("gsis_id", ""))
        if pd.isna(player_id):
            player_id = ""

        # Injured players are zeroed before anything else
        if self.injury_analyzer.should_zero_out_player(player_name, team, player_id):
            adjustment = self.injury_analyzer.get_adjustment_info(player_name, team, player_id)
            return {
                "player_id": player_id,
                "player_name": player_name,
                "position": position,
                "team": team,
                "fanduel_fantasy_points": 0.0,
                "prediction_type": "injured_out",
                "injury_status": "OUT",
                "injury_reason": adjustment["reason"],
            }

        player_data = self._player_history(player_name, player_id)

        # "Recent" = this season or last; need 2+ games for an ML projection
        recent_data = player_data[player_data["season"] >= self.season - 1]
        actual_games = recent_data[recent_data["week"] != "AVG"]
        if len(actual_games) < 2:
            if self.rookie_predictor:
                rookie_pred = self.rookie_predictor.predict_rookie(
                    player_name, position, team, player_id
                )
                if rookie_pred:
                    self._apply_rookie_role(rookie_pred, player_name, position, team,
                                            player_id)
                    self._apply_new_starter(rookie_pred, player_name, position, team,
                                            player_id, actual_games)
                    return {
                        "player_id": player_id,
                        "player_name": player_name,
                        "position": position,
                        "team": team,
                        **rookie_pred,
                    }
            logger.info("%s has no recent data, skipping", player_name)
            return None

        recent_stats = recent_data.sort_values(["season", "week"]).iloc[[-1]]
        opp_features = self._opponent_features(team, position)
        input_df = model_mod.build_input_rows(
            self.trained, recent_stats, [position], [team],
            opponent_features=opp_features,
        )
        prediction = model_mod.predict_batch(self.trained, input_df).iloc[0]
        result = prediction.to_dict()

        # Blend with the player's own recent scoring form. The network shrinks
        # hard toward the positional mean (it is minimizing per-game error on a
        # very noisy target), which flattens the board — Josh Allen and Jared
        # Goff land within 0.01 points of each other. See blend.py.
        blend_ratio = 1.0
        if self.blend_form:
            from . import blend as blend_mod

            preseason = self._is_preseason()
            form = blend_mod.recent_form_from_rows(
                recent_stats, preseason=preseason
            ).iloc[0]
            # How many recent games back the form window — too few and the
            # "trailing average" is one game wearing a five-game label.
            n_form_games = len(actual_games)
            # Trailing-16 regular-season points: the top-tier key (blend.py)
            form16 = None
            if not preseason and "fanduel_fantasy_points" in actual_games.columns:
                reg = regular_games(actual_games).sort_values(["season", "week"])
                form16 = blend_mod.tier_form(reg["fanduel_fantasy_points"])
            blended = blend_mod.blend_value(
                result["fanduel_fantasy_points"], form, position,
                weights=blend_mod.weights_for_mode(preseason),
                n_games=n_form_games, form16=form16,
            )
            # Volume correction for the hot RBs/WRs (volume.py). Folded in
            # before blend_ratio so the floor/ceiling band moves with it.
            from . import volume

            if (volume.ENABLED and not preseason
                    and "fanduel_fantasy_points" in actual_games.columns):
                form5 = blend_mod.tier_form(reg["fanduel_fantasy_points"], 5)
                this_season = reg[pd.to_numeric(reg["season"], errors="coerce") == self.season]
                blended = max(0.0, blended + volume.adjustment(
                    position, form5, volume.xfp_prior(position, this_season)))
            if form16 is not None:
                blended = blend_mod.add_slow_form(
                    blended, position, form16,
                    blend_mod.slow_form(reg["fanduel_fantasy_points"]))
            if result["fanduel_fantasy_points"]:
                blend_ratio = blended / result["fanduel_fantasy_points"]
            # Each component is blended against its OWN trailing average rather
            # than scaled by the points ratio — the components shrink toward the
            # positional mean independently of the total, which is how a QB who
            # gained 1 rushing yard all season projected for ~160. See blend.py.
            forms = None
            if blend_mod.uses_fading_form(self.season, self.week):
                forms = blend_mod.component_form(
                    player_data[player_data["week"] != "AVG"])
            result = blend_mod.blend_components(
                result, recent_stats, fallback_ratio=blend_ratio,
                n_games=n_form_games, forms=forms)
            result["fanduel_fantasy_points"] = blended

        # Depth-chart role adjustment: scale the per-game number to a snap-share
        # proxy for the player's depth rank, so a non-starter isn't read at a
        # starter's rate. This uses the full rank (not just role == "backup", so
        # deep backups no longer escape) and does NOT gate on production (the old
        # avg_fppg < 8.0 gate let inflated injury fill-ins through — exactly the
        # players we most want to discount). See roles.py.
        from . import roles

        depth_role = self.depth_analyzer.get_player_role(player_name, team, player_id)
        depth_rank = depth_role["depth_rank"] if depth_role else None
        role_mult = roles.per_game_role_multiplier(position, depth_rank)
        out_ranks = self._out_ranks(team, position)
        if role_mult < 1.0:
            # Scale the components too, not only the points total. They used to
            # be left alone, and the consequence is invisible in fantasy output
            # but not in a prop: the per-game numbers a yardage line settles on
            # kept a starter's rate while the points beside them were correctly
            # discounted. Jacksonville, week 1 2026 — Chris Rodriguez Jr. as RB2
            # carried 4.6 projected points (x0.80 applied) alongside 53.5
            # projected rushing yards (untouched), above the RB1 the market
            # priced 17 yards higher.
            for stat in roles.ROLE_SCALED_COMPONENTS:
                if isinstance(result.get(stat), (int, float)):
                    result[stat] *= role_mult
            result["fanduel_fantasy_points"] *= role_mult  # floor/ceiling scaled below too
            adjustment = f"{position} depth-rank {roles.norm_rank(depth_rank)} x{role_mult:.2f}"
        else:
            adjustment = "no adjustment"

        # Promotion: the discount above describes a healthy room, and in a week
        # when the player ahead of him is out it is charging a backup's rate to
        # the man doing the starter's job. Measured as the most expensive error
        # in this file — an RB2 with his starter out was projected at x0.80 of a
        # backup's baseline when the truth is nearer x1.4 of it
        # (EXPERIMENTS.md, "The starter is out").
        promo = roles.promotion_multiplier(position, depth_rank, out_ranks)
        if promo != 1.0:
            for stat in roles.ROLE_SCALED_COMPONENTS:
                if isinstance(result.get(stat), (int, float)):
                    result[stat] *= promo
            result["fanduel_fantasy_points"] *= promo
            ahead = ", ".join(str(roles.norm_rank(r)) for r in sorted(out_ranks))
            adjustment = (f"{adjustment}; promoted to "
                          f"{roles.effective_rank(depth_rank, out_ranks)} "
                          f"(rank {ahead} out) x{promo:.2f}")
        # A quarterback who has just taken the job: his form is the bench's.
        from . import starters

        new_starter = 0.0
        band_keys = ("floor", "projection_median", "ceiling")
        if depth_role and not self._is_preseason():
            new_starter = starters.pull(
                position, roles.effective_rank(depth_rank, out_ranks), actual_games)
        if new_starter:
            starters.apply(result, new_starter,
                           [k for k in starters.NEW_STARTER_LINE if k not in band_keys])
            adjustment = f"{adjustment}; new starter, {new_starter:.0%} a new starter's line"
        result["fanduel_fantasy_points"] = round(result["fanduel_fantasy_points"], 1)

        rookie = features.is_rookie(player_name, player_id, self.history, self.season)
        result.update({
            "player_id": player_id,
            "player_name": player_name,
            "position": position,
            "team": team,
            "prediction_type": "rookie_ml" if rookie else "veteran_ml",
            "depth_chart_role": depth_role["role"] if depth_role else "unknown",
            "depth_rank": depth_role["depth_rank"] if depth_role else "N/A",
            "role_adjustment": adjustment,
        })

        # Floor / median / ceiling range from the quantile model, if provided
        if self.quantile_model is not None:
            from . import quantiles as q_mod

            q_input = model_mod.build_input_rows(
                self.quantile_model, recent_stats, [position], [team],
                opponent_features=opp_features,
            )
            qp = q_mod.predict_quantiles(self.quantile_model, q_input).iloc[0]
            qcols = [f"q{int(round(q * 100))}" for q in self.quantile_model.quantiles]
            median_col = "q50" if "q50" in qcols else qcols[len(qcols) // 2]
            # Same depth-rank and form-blend scaling as the mean, so the band
            # travels with the projection instead of drifting away from it.
            band_mult = role_mult * blend_ratio
            result["floor"] = round(float(qp[qcols[0]]) * band_mult, 1)
            result["projection_median"] = round(float(qp[median_col]) * band_mult, 1)
            result["ceiling"] = round(float(qp[qcols[-1]]) * band_mult, 1)
            starters.apply(result, new_starter, band_keys)
            for key in band_keys:
                result[key] = round(result[key], 1)

        return result

    # -- position / week --------------------------------------------------

    def predict_position(self, position, players=None):
        """Project every rostered player at a position. Returns a DataFrame.

        Args:
            players: optional list of names to restrict to (substring match)
        """
        from tqdm import tqdm

        roster_rows = self.rosters[self.rosters["position"] == position]
        if players:
            mask = pd.Series(False, index=roster_rows.index)
            for name in players:
                mask |= roster_rows["player_name"].str.contains(name, case=False, na=False)
            roster_rows = roster_rows[mask]

        predictions = []
        processed = set()
        print(f"\nGenerating predictions for {len(roster_rows)} {position}s...")

        for _, player in tqdm(roster_rows.iterrows(), total=len(roster_rows),
                              desc=f"Predicting {position}"):
            player_name = player["player_name"]
            team = _extract_team(player)
            player_id = player.get("player_id", player.get("gsis_id", ""))
            if player_id is None or pd.isna(player_id):
                player_id = ""
            # One projection per player id; the name only stands in without one.
            key = player_id or f"name:{player_name}"
            if key in processed:
                continue

            if self.injury_analyzer.should_zero_out_player(player_name, team, player_id):
                adjustment = self.injury_analyzer.get_adjustment_info(
                    player_name, team, player_id)
                processed.add(key)
                predictions.append({
                    "player_id": player_id,
                    "player_name": player_name,
                    "position": position,
                    "team": team,
                    "fanduel_fantasy_points": 0.0,
                    "prediction_type": "injured_out",
                    "injury_status": "OUT",
                    "injury_reason": adjustment["reason"],
                    "role_adjustment": adjustment["reason"],
                })
                continue

            # Skip players off the active roster (practice squad etc.) unless
            # they're a backup elevated by an injury
            if (not projectable_status(player.get("status"), player.get("week"), self.week)
                    and not self.injury_analyzer.should_boost_backup(
                        player_name, team, player_id)):
                continue

            pred = self._predict_roster_row(player)
            if pred:
                processed.add(key)
                predictions.append(pred)

        if not predictions:
            return pd.DataFrame()

        df = pd.DataFrame(predictions)
        ids = df["player_id"].where(df["player_id"].astype(str) != "",
                                    "name:" + df["player_name"].astype(str))
        df = df[~ids.duplicated(keep="first")]
        df = df.sort_values("fanduel_fantasy_points", ascending=False).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
        return df

    def run(self, positions=None, players=None, output_dir=config.PREDICTIONS_DIR,
            save=True):
        """Project a full week. Returns {position: DataFrame}.

        Args:
            positions: subset of positions (default: QB/RB/WR/TE)
            players: restrict to specific player names (substring match)
            output_dir: where CSVs are written when save=True
        """
        positions = positions or config.POSITIONS
        results = {}

        for position in positions:
            df = self.predict_position(position, players=players)
            if df.empty:
                continue
            results[position] = df

            if save:
                os.makedirs(output_dir, exist_ok=True)
                filename = os.path.join(
                    output_dir,
                    f"{position}_predictions_week{self.week}_season{self.season}.csv",
                )
                df.to_csv(filename, index=False)
                print(f"Saved {len(df)} {position} projections to {filename}")

            healthy = df[~df["prediction_type"].str.contains("injured", na=False)]
            has_range = "floor" in df.columns
            print(f"\nTop {position}s for week {self.week}:")
            for _, p in healthy.head(10).iterrows():
                range_str = ""
                if has_range and not pd.isna(p.get("floor")):
                    range_str = f"  range {p['floor']:.0f}-{p['ceiling']:.0f}"
                print(f"  {p['rank']:3d}. {p['player_name']:24s} "
                      f"{p['fanduel_fantasy_points']:5.1f} pts{range_str} "
                      f"[{p['prediction_type']}]")

        return results
