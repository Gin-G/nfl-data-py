"""A quarterback who has just taken the job (nfl_projections/starters.py)."""
import pandas as pd
import pytest

from nfl_projections import starters
from nfl_projections.predict import DepthChartAnalyzer, Projector


def games(*work, season=2026):
    return pd.DataFrame({"season": season, "week": range(1, len(work) + 1),
                         "attempts": work, "carries": 0})


def test_counts_led_games_in_the_last_five_only():
    assert starters.recent_starts(games(30, 30, 0, 0, 1, 0, 25)) == 1
    assert starters.recent_starts(games()) == 0


def test_newest_games_count_whatever_order_they_arrive_in():
    g = games(0, 0, 0, 30, 30, 30, 30, 30).iloc[::-1]
    assert starters.recent_starts(g) == 5


def test_missing_usage_changes_nothing():
    g = games(0, 0).drop(columns=["attempts", "carries"])
    assert starters.pull("QB", 1, g) == 0.0


@pytest.mark.parametrize("work,weight", [
    ((0, 0, 0, 0, 0), 1.0), ((0, 0, 0, 0, 30), 0.8), ((0, 0, 30, 30, 30), 0.4),
    ((0, 30, 30, 30, 30), 0.0), ((30,) * 5, 0.0)])
def test_the_pull_fades_with_each_start(work, weight):
    assert starters.pull("QB", 1, games(*work)) == pytest.approx(weight)


def test_only_an_effective_starting_quarterback():
    bench = games(0, 0, 0, 0, 0)
    assert starters.pull("QB", 2, bench) == 0.0
    assert starters.pull("RB", 1, bench) == 0.0


def test_points_and_yards_move_together():
    line = {"fanduel_fantasy_points": 4.0, "passing_yards": 20.0, "receptions": 0.0}
    starters.apply(line, 0.5)
    assert line == {"fanduel_fantasy_points": pytest.approx(9.4),
                    "passing_yards": pytest.approx(117.0), "receptions": 0.0}


class TestRookie:
    def projector(self, out=(), preseason=False):
        charts = pd.DataFrame({"team": "PIT", "pos_abb": "QB", "pos_rank": [1, 2],
                               "player_name": ["First Man", "Second Man"]})
        p = Projector.__new__(Projector)
        p.depth_analyzer = DepthChartAnalyzer(charts)
        p._out_rank_cache = {("PIT", "QB"): out}
        p._preseason = preseason
        return p

    def project(self, name, **kw):
        pred = {"fanduel_fantasy_points": 7.6, "passing_yards": 120.0}
        self.projector(**kw)._apply_new_starter(pred, name, "QB", "PIT", "", games(0))
        return pred["fanduel_fantasy_points"]

    def test_first_start(self):
        assert self.project("First Man") == 14.8

    def test_backup_only_when_the_man_ahead_is_out(self):
        assert self.project("Second Man") == 7.6
        assert self.project("Second Man", out=(1,)) == 14.8

    def test_preseason_board_is_left_alone(self):
        assert self.project("First Man", preseason=True) == 7.6

    def test_the_whole_row_for_a_rookie_making_his_first_start(self):
        """Through _predict_roster_row, as a weekly run calls it."""
        class Healthy:
            def should_zero_out_player(self, *a):
                return False

        class Prior:
            def predict_rookie(self, *a):
                return {"fanduel_fantasy_points": 7.6, "passing_yards": 120.0, "floor": 1.0,
                        "projection_median": 7.6, "ceiling": 15.0, "prediction_type": "rookie_prior"}

        p = self.projector()
        p.season, p.injury_analyzer, p.rookie_predictor = 2026, Healthy(), Prior()
        p._player_history = lambda *a: games(7)
        row = p._predict_roster_row(pd.Series({"player_name": "First Man", "position": "QB",
                                               "team": "PIT", "player_id": "00-1"}))
        assert row["fanduel_fantasy_points"] == 14.8
        assert (row["floor"], row["ceiling"], row["passing_yards"]) == (3.6, 28.9, 214.0)
        assert row["prediction_type"] == "rookie_prior"
