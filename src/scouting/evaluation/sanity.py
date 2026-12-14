"""Chequeos de cordura ("face validity") con conocimiento futbolístico.

Si pido "volante central que recupere pelotas" en 2015/16 y Kanté no aparece
cerca del top, algo está mal (en los datos, en las features o en el parser).
No prueba que el sistema sea bueno, pero detecta rápido cuando está roto.
Funciona como un test de regresión: correrlo después de cada cambio.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from scouting.config import PROJECT_ROOT
from scouting.query.catalog import normalize
from scouting.query.parsers import QueryParser
from scouting.recommender.percentile import PercentileRecommender

SANITY_FILE = PROJECT_ROOT / "evaluation" / "sanity_checks.yaml"


def run_sanity(parser: QueryParser, recommender: PercentileRecommender, path: Path = SANITY_FILE) -> pd.DataFrame:
    with open(path, encoding="utf-8") as f:
        checks = yaml.safe_load(f)["checks"]
    rows = []
    for chk in checks:
        k = chk.get("k", 20)
        rec = recommender.recommend(parser.parse(chk["query"]), top_k=k)
        names = [normalize(n) for n in rec.ranking["player_name"]]
        found = [p for p in chk["expect_any"] if any(normalize(p) in n for n in names)]
        rows.append(
            {
                "query": chk["query"],
                "k": k,
                "expected": ", ".join(chk["expect_any"]),
                "found": ", ".join(found),
                "pass": len(found) >= chk.get("min_found", 1),
            }
        )
    return pd.DataFrame(rows)
