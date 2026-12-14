"""Parser de StatsBomb con un partido sintético mínimo (no necesita internet)."""

import pytest

from scouting.data.providers.statsbomb.parser import parse_match
from scouting.data.schema import validate_player_match

MATCH = {"competition": "Test League", "season": "2015/2016", "match_id": 1, "match_date": "2015-08-01"}


def ev(i, period, minute, type_, team="A", player=None, position="Center Forward", **extra):
    e = {"id": f"e{i}", "period": period, "minute": minute, "second": 0,
         "type": {"name": type_}, "team": {"name": team}, **extra}
    if player:
        e["player"] = {"id": player, "name": f"P{player}"}
        e["position"] = {"name": position}
    return e


def starting_xi(team, players):
    return {"id": f"xi{team}", "period": 1, "minute": 0, "second": 0, "type": {"name": "Starting XI"},
            "team": {"name": team},
            "tactics": {"lineup": [{"player": {"id": p}, "position": {"name": pos}} for p, pos in players]}}


@pytest.fixture
def parsed():
    events = [
        starting_xi("A", [(1, "Center Forward"), (2, "Center Attacking Midfield")]),
        starting_xi("B", [(10, "Center Back")]),
        # Pase de 2 que asiste el remate-gol de 1
        ev(1, 1, 10, "Pass", player=2, position="Center Attacking Midfield", location=[80, 40],
           **{"pass": {"end_location": [110, 40], "length": 30, "goal_assist": True}}),
        ev(2, 1, 10, "Shot", player=1, location=[110, 40],
           shot={"statsbomb_xg": 0.4, "outcome": {"name": "Goal"}, "key_pass_id": "e1", "type": {"name": "Open Play"}}),
        ev(3, 1, 20, "Dribble", player=1, location=[90, 40], dribble={"outcome": {"name": "Complete"}}),
        ev(4, 1, 21, "Dribble", player=1, location=[90, 40], dribble={"outcome": {"name": "Incomplete"}}),
        ev(5, 1, 46, "Half End", team="A"),  # 1T dura 46'
        # 2T: el 10 es expulsado al 60', el 2 sale por el 3 al 75'
        ev(6, 2, 60, "Bad Behaviour", team="B", player=10, position="Center Back",
           bad_behaviour={"card": {"name": "Red Card"}}),
        ev(7, 2, 75, "Substitution", player=2, position="Center Attacking Midfield",
           substitution={"replacement": {"id": 3, "name": "P3"}}),
        ev(8, 2, 80, "Pressure", player=3, position="Left Wing", location=[100, 20]),
        ev(9, 2, 92, "Half End", team="A"),  # 2T dura 47'
    ]
    lineups = [{"team_name": "A", "lineup": [{"player_id": i, "player_name": f"Player {i}", "player_nickname": None}
                                              for i in (1, 2, 3)]},
               {"team_name": "B", "lineup": [{"player_id": 10, "player_name": "Player 10", "player_nickname": "Diez"}]}]
    df = validate_player_match(parse_match(events, lineups, MATCH))
    return df.set_index("player_id")


def test_minutes_include_stoppage_time(parsed):
    assert parsed.loc["1", "minutes"] == pytest.approx(46 + 47)


def test_substitution_minutes(parsed):
    assert parsed.loc["2", "minutes"] == pytest.approx(46 + 30)
    assert parsed.loc["3", "minutes"] == pytest.approx(17)
    assert not parsed.loc["3", "started"]


def test_red_card_ends_minutes(parsed):
    assert parsed.loc["10", "minutes"] == pytest.approx(46 + 15)
    assert parsed.loc["10", "red_cards"] == 1


def test_goal_assist_and_xa(parsed):
    assert parsed.loc["1", "goals"] == 1
    assert parsed.loc["1", "xg"] == pytest.approx(0.4)
    assert parsed.loc["2", "assists"] == 1
    assert parsed.loc["2", "xa"] == pytest.approx(0.4)
    assert parsed.loc["2", "key_passes"] == 1
    assert parsed.loc["2", "passes_into_box"] == 1


def test_dribbles_and_roles(parsed):
    assert parsed.loc["1", "dribbles"] == 2
    assert parsed.loc["1", "dribbles_completed"] == 1
    assert parsed.loc["1", "role"] == "ST"
    assert parsed.loc["3", "role"] == "W"
    assert parsed.loc["10", "player_name"] == "Diez"  # usa el apodo si existe
