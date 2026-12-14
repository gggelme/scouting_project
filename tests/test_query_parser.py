"""Parser por keywords (rápido, sin modelo de embeddings)."""

import pytest

from scouting.query.parsers import KeywordParser


@pytest.fixture(scope="module")
def parser():
    return KeywordParser()


def pairs(intent):
    return intent.pairs()


def test_example_query(parser):
    i = parser.parse("Un jugador que haya jugado mucho tiempo, sea joven y regatee mucho y pierda poco balón")
    assert pairs(i) == {("minutes", "high"), ("age", "low"), ("dribbles_p90", "high"), ("ball_loss_pct", "low")}


def test_negation_flips_direction(parser):
    assert ("ball_loss_pct", "low") in pairs(parser.parse("que no pierda la pelota"))
    assert ("ball_loss_pct", "high") in pairs(parser.parse("que pierda la pelota"))
    # una keyword que ya es "baja", negada, se vuelve alta
    assert ("ball_loss_pct", "high") in pairs(parser.parse("que no cuide la pelota"))


def test_not_negation_phrase(parser):
    assert ("pressures_p90", "high") in pairs(parser.parse("muy trabajador sin la pelota"))


def test_roles_and_competitions(parser):
    i = parser.parse("un lateral de la Premier que tire centros")
    assert i.roles == ["FB"]
    assert i.competitions == ["Premier League"]
    assert ("crosses_p90", "high") in pairs(i)


def test_more_specific_role_wins(parser):
    assert parser.parse("volante central").roles == ["DM"]
    assert parser.parse("un central").roles == ["CB"]


def test_numeric_filters(parser):
    i = parser.parse("delantero sub 23 con más de 1500 minutos")
    assert i.max_age == 23
    assert i.min_minutes == 1500


def test_multiple_features_in_one_clause(parser):
    assert pairs(parser.parse("un pibe con mucha llegada al gol")) >= {("age", "low")}


def test_importance_carries_to_next_clause(parser):
    i = parser.parse("que intercepte, sobre todo que cuide la pelota")
    weights = {c.feature: c.weight for c in i.criteria}
    assert weights["ball_loss_pct"] == 2.0
    assert weights["interceptions_p90"] == 1.0


def test_unsupported_concept_warns(parser):
    i = parser.parse("un extremo rápido")
    assert i.warnings and "velocidad" in i.warnings[0].lower()
    assert not i.criteria
