import numpy as np
import pandas as pd

from nfl_projections import upside


def _weekly(rows):
    cols = ["season", "week", "team", "position", "player_id", "player_display_name",
            "targets", "carries", "attempts"]
    d = pd.DataFrame(rows, columns=cols)
    for c in ("receiving_tds", "rushing_tds", "passing_tds"):
        d[c] = 0
    return d


def _room(weeks=(1, 2, 3, 4), extra_week=None):
    rows = []
    for w in weeks:
        rows += [
            (2026, w, "AAA", "QB", "q1", "Q One", 0, 2, 35),
            (2026, w, "AAA", "QB", "q2", "Q Two", 0, 0, 1),
            (2026, w, "AAA", "RB", "r1", "R One", 3, 18, 0),
            (2026, w, "AAA", "RB", "r2", "R Two", 2, 6, 0),
            (2026, w, "AAA", "RB", "r3", "R Three", 1, 2, 0),
            (2026, w, "AAA", "WR", "w1", "W One", 10, 0, 0),
            (2026, w, "AAA", "WR", "w2", "W Two", 6, 0, 0),
            (2026, w, "AAA", "TE", "t1", "T One", 4, 0, 0),
        ]
    if extra_week:
        rows.append((2026, extra_week, "AAA", "RB", "r3", "R Three", 30, 30, 0))
    return _weekly(rows)


def test_usage_never_sees_the_week_it_is_for():
    a = upside.usage(_room(), 2026, 5)
    b = upside.usage(_room(extra_week=5), 2026, 5)
    pd.testing.assert_frame_equal(a, b)


def test_lookback_is_the_teams_last_games():
    u = upside.usage(_room(weeks=range(1, 9)), 2026, 9, lookback=4)
    assert (u.games == 4).all()


def test_next_up_is_the_healthy_usage_leader_when_the_leader_is_out():
    u = upside.usage(_room(), 2026, 5)
    f = upside.flags(u, {"r1"}).set_index("player_id")
    assert "r1" not in f.index
    assert f.loc["r2", "next_up"] and not f.loc["r3", "next_up"]
    assert f.loc["r2", "steps_up"] == 1 and f.loc["r3", "steps_up"] == 1
    assert f.loc["r2", "vacated_car"] > 0.5


def test_backup_out_promotes_nobody():
    u = upside.usage(_room(), 2026, 5)
    f = upside.flags(u, {"r2"}).set_index("player_id")
    assert not f.next_up.any()
    assert f.loc["r1", "steps_up"] == 0


def test_qb_change_and_vacated_targets():
    u = upside.usage(_room(), 2026, 5)
    f = upside.flags(u, {"q1", "w1"}).set_index("player_id")
    assert f.loc["w2", "qb1_out"] and f.loc["q2", "next_up"]
    assert abs(f.loc["t1", "vacated_tgt"] - 10 / 26) < 1e-9


def test_labels_kinds_and_order():
    u = upside.usage(_room(), 2026, 5)
    f = upside.flags(u, {"q1", "w1"})
    lab = upside.labels(f.assign(volume_td_gap=np.nan)).set_axis(f.player_id)
    assert lab["w2"].startswith("[upside] starter out: next up")
    assert "[caution] QB change" in lab["w2"]
    assert lab["q2"] == "[upside] starter out: next up"


def test_rows_without_usage_carry_no_flags():
    # a board row joined to no usage line has NaN everywhere; NaN is truthy
    row = pd.DataFrame([{"player_id": "x", "position": "WR", "next_up": np.nan,
                         "steps_up": np.nan, "qb1_out": np.nan, "vacated_tgt": np.nan,
                         "tgt_share": np.nan, "volume_td_gap": np.nan}])
    assert upside.labels(row).iloc[0] == ""
    assert upside.upside_score(row).iloc[0] == 0


def test_flags_do_not_depend_on_who_the_players_are():
    w = _room()
    u1 = upside.usage(w, 2026, 5)
    f1 = upside.flags(u1, {"r1", "q1"})
    ren = {p: f"z{i}" for i, p in enumerate(sorted(w.player_id.unique()))}
    w2 = w.assign(player_id=w.player_id.map(ren),
                  player_display_name="Someone " + w.player_id.map(ren))
    u2 = upside.usage(w2, 2026, 5)
    f2 = upside.flags(u2, {ren["r1"], ren["q1"]})
    f2 = f2.assign(player_id=f2.player_id.map({v: k for k, v in ren.items()}))
    key = ["player_id"]
    pd.testing.assert_frame_equal(f1.sort_values(key).reset_index(drop=True),
                                  f2.sort_values(key).reset_index(drop=True))
    assert list(upside.labels(f1.sort_values(key))) == list(upside.labels(f2.sort_values(key)))
