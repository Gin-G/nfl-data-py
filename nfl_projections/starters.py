"""A backup quarterback who takes the job is not projected off the bench.

Form is a player's last five games. For a quarterback who has just taken over
those are games he watched, so the board had him at 4-11 points in weeks new
starters score 14.8. Measured on the production replica, 2025 and 2026
(experiments/new_starter.py; EXPERIMENTS.md, 2026-12-31).

The correction pulls an effective starter toward an ordinary new starter's
line by the share of his last five games he did not start, and is gone after
four starts. Quarterbacks only: the same rule for backs saved nothing that
could be told from noise.
"""
import pandas as pd

WINDOW = 5
MAX_STARTS = 3
# Throws plus carries that mark a game he led. 18 is a full half or more.
STARTER_WORK = 18

# The mean line of a team's lead quarterback who had led at most two of his
# previous five games, 2019-24 (n=426). Neither season it was tested on is in it.
# The band is that group's 5th, 50th and 95th percentile.
NEW_STARTER_LINE = {
    "fanduel_fantasy_points": 14.8,
    "passing_yards": 214.0, "passing_tds": 1.14, "passing_interceptions": 0.82,
    "rushing_yards": 15.6, "rushing_tds": 0.14,
    "floor": 3.6, "projection_median": 13.6, "ceiling": 28.9,
}


def recent_starts(games) -> int:
    """How many of his last ``WINDOW`` games he led. ``games`` holds no season rows."""
    if games is None or not len(games):
        return 0
    work = sum(pd.to_numeric(games[c], errors="coerce").fillna(0.0)
               for c in ("attempts", "carries") if c in games.columns)
    if not isinstance(work, pd.Series):
        return WINDOW          # no usage columns: nothing to go on, change nothing
    order = pd.DataFrame({"season": pd.to_numeric(games["season"], errors="coerce"),
                          "week": pd.to_numeric(games["week"], errors="coerce"), "work": work})
    last = order.sort_values(["season", "week"]).tail(WINDOW)
    return int((last["work"] >= STARTER_WORK).sum())


def pull(position, effective_rank, games) -> float:
    """Weight on the new starter's line, 0 when the correction does not apply."""
    if position != "QB" or effective_rank != 1:
        return 0.0
    starts = recent_starts(games)
    return 0.0 if starts > MAX_STARTS else 1.0 - starts / WINDOW


def apply(result, weight, keys=None) -> None:
    """Move ``result``'s line toward the new starter's by ``weight``, in place."""
    if weight <= 0:
        return
    for key in keys or NEW_STARTER_LINE:
        if isinstance(result.get(key), (int, float)):
            result[key] = (1 - weight) * result[key] + weight * NEW_STARTER_LINE[key]
