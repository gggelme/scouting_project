"""Impacto de los errores del parser en el ranking final (evaluación end-to-end).

Para cada consulta etiquetada:
- ranking "ideal" = el recomendador corriendo con la interpretación CORRECTA (gold).
- ranking "real"  = el recomendador corriendo con lo que entendió el parser.

Si el parser acertó todo, los dos rankings son idénticos (nDCG = 1).
Un parser con F1 = 0.8 puede dar nDCG = 0.95 (erró algo poco importante)
o nDCG = 0.3 (erró justo lo que define el ranking). Esto mide eso.

Ojo: esto NO mide si el recomendador es "bueno" en sentido absoluto. Mide la
fidelidad a la consulta. Para la calidad absoluta hace falta feedback humano
(ver README, sección Evaluación).
"""

from __future__ import annotations

import pandas as pd

from scouting.evaluation.metrics import ndcg_at_k, overlap_at_k
from scouting.evaluation.parser_eval import LabeledQuery, load_labeled
from scouting.query.parsers import QueryParser
from scouting.recommender.percentile import PercentileRecommender


def evaluate_ranking(
    parser: QueryParser,
    recommender: PercentileRecommender,
    labeled: list[LabeledQuery] | None = None,
    k: int = 10,
) -> pd.DataFrame:
    rows = []
    for lq in labeled or load_labeled():
        gold_scores = recommender.rank_all(lq.gold_intent())
        pred_scores = recommender.rank_all(parser.parse(lq.query))
        # Relevancia = score gold, elevado al cubo para que el top pese mucho más
        relevance = (gold_scores**3).to_dict()
        rows.append(
            {
                "query": lq.query,
                f"ndcg@{k}": ndcg_at_k(list(pred_scores.index), relevance, k),
                f"overlap@{k}": overlap_at_k(list(pred_scores.index), list(gold_scores.index), k),
            }
        )
    return pd.DataFrame(rows)
