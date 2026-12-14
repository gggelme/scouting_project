"""Evaluación del parser contra consultas etiquetadas a mano.

Es la evaluación más importante: si el parser entiende mal la consulta, el
ranking va a ser "correcto" para una pregunta que nadie hizo.

Métricas (sobre pares (feature, dirección)):
- precision: de los criterios que el parser sacó, ¿cuántos eran correctos?
- recall:    de los criterios esperados, ¿cuántos encontró?
- f1:        media armónica de las dos.
- feature_recall: encontró la feature, aunque haya errado la dirección.
- direction_acc:  entre las features encontradas, % con la dirección correcta.
- roles_ok / comps_ok: acertó los filtros de posición / liga.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from scouting.config import PROJECT_ROOT
from scouting.evaluation.metrics import prf
from scouting.query.intent import QueryIntent
from scouting.query.parsers import QueryParser

LABELED_FILE = PROJECT_ROOT / "evaluation" / "labeled_queries.yaml"


@dataclass
class LabeledQuery:
    query: str
    expected: dict[str, str]
    roles: list[str]
    competitions: list[str]
    min_minutes: float | None = None

    def gold_intent(self) -> QueryIntent:
        from scouting.query.intent import Criterion

        return QueryIntent(
            query=self.query,
            criteria=[Criterion(f, d) for f, d in self.expected.items()],
            roles=self.roles,
            competitions=self.competitions,
            min_minutes=self.min_minutes,
        )


def load_labeled(path: Path = LABELED_FILE) -> list[LabeledQuery]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)["queries"]
    return [
        LabeledQuery(q["query"], q["expected"], q.get("roles", []), q.get("competitions", []), q.get("min_minutes"))
        for q in raw
    ]


def evaluate_parser(parser: QueryParser, labeled: list[LabeledQuery] | None = None) -> pd.DataFrame:
    rows = []
    for lq in labeled or load_labeled():
        intent = parser.parse(lq.query)
        pred = intent.pairs()
        gold = set(lq.expected.items())
        p, r, f = prf(pred, gold)
        pred_feats = {f for f, _ in pred}
        found = [f for f in lq.expected if f in pred_feats]
        dir_ok = sum((f, lq.expected[f]) in pred for f in found)
        rows.append(
            {
                "query": lq.query,
                "precision": p,
                "recall": r,
                "f1": f,
                "feature_recall": len(found) / len(lq.expected),
                "direction_hits": dir_ok,
                "direction_total": len(found),
                "roles_ok": set(intent.roles) == set(lq.roles),
                "comps_ok": set(intent.competitions) == set(lq.competitions),
                "missing": sorted(gold - pred),
                "extra": sorted(pred - gold),
            }
        )
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame) -> dict[str, float]:
    return {
        "precision": results["precision"].mean(),
        "recall": results["recall"].mean(),
        "f1": results["f1"].mean(),
        "feature_recall": results["feature_recall"].mean(),
        "direction_acc": results["direction_hits"].sum() / max(results["direction_total"].sum(), 1),
        "roles_ok": results["roles_ok"].mean(),
        "comps_ok": results["comps_ok"].mean(),
        "perfect_queries": (results["f1"] == 1).mean(),
    }
