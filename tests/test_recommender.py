import pandas as pd
import pytest

from scouting.data.schema import SchemaError, validate_player_match
from scouting.evaluation.metrics import ndcg_at_k, precision_at_k, prf
from scouting.query.intent import Criterion, QueryIntent
from scouting.recommender.percentile import PercentileRecommender


@pytest.fixture
def table():
    return pd.DataFrame(
        {
            "player_name": ["A", "B", "C", "D"],
            "team": ["T"] * 4,
            "competition": ["L1", "L1", "L2", "L2"],
            "role": ["W", "W", "CB", "W"],
            "minutes": [3000, 2000, 2500, 300],
            "dribbles_p90": [5.0, 1.0, 0.5, 9.0],
            "ball_loss_pct": [0.10, 0.02, 0.01, 0.30],
        }
    )


def rec(table, **kw):
    return PercentileRecommender(table, min_minutes=900, **kw)


def test_direction_high_and_low(table):
    r = rec(table)
    top = r.recommend(QueryIntent("x", [Criterion("dribbles_p90", "high")]), 10).ranking
    assert list(top["player_name"]) == ["A", "B", "C"]  # D no llega a los minutos
    top = r.recommend(QueryIntent("x", [Criterion("ball_loss_pct", "low")]), 10).ranking
    assert top.iloc[0]["player_name"] == "C"


def test_filters(table):
    r = rec(table)
    res = r.recommend(QueryIntent("x", [Criterion("dribbles_p90", "high")], roles=["W"], competitions=["L1"]), 10)
    assert set(res.ranking["player_name"]) == {"A", "B"}


def test_missing_feature_warns(table):
    intent = QueryIntent("x", [Criterion("age", "low"), Criterion("dribbles_p90", "high")])
    res = rec(table).recommend(intent, 10)
    assert any("Edad" in w for w in intent.warnings)
    assert [c.feature for c in res.used_criteria] == ["dribbles_p90"]


def test_geometric_penalizes_weak_spots(table):
    intent = QueryIntent("x", [Criterion("dribbles_p90", "high"), Criterion("ball_loss_pct", "low")])
    geo = rec(table, aggregation="geometric").recommend(intent, 10).ranking.set_index("player_name")["score"]
    mean = rec(table, aggregation="mean").recommend(intent, 10).ranking.set_index("player_name")["score"]
    assert geo["A"] < mean["A"]


def test_similar_players(table):
    from scouting.recommender.similarity import similar_players

    table = table.assign(minutes=[3000, 2000, 2500, 3000])
    out = similar_players(table, 0, top_k=3, features=["dribbles_p90", "ball_loss_pct"])
    assert 0 not in out.index
    assert out.iloc[0]["player_name"] == "D"  # el más parecido a A: mucho regate y mucha pérdida


def test_metrics():
    assert ndcg_at_k(["a", "b"], {"a": 3, "b": 1}, 2) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], {"a": 3, "b": 1}, 2) < 1.0
    assert precision_at_k(["a", "x"], {"a"}, 2) == 0.5
    assert prf({1, 2}, {2, 3}) == (0.5, 0.5, 0.5)


def test_schema_rejects_missing_columns():
    with pytest.raises(SchemaError):
        validate_player_match(pd.DataFrame({"player_id": ["1"]}))
