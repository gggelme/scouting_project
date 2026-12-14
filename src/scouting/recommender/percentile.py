"""Recomendador por percentiles ponderados.

Para una consulta con criterios [(feature, alto/bajo, peso), ...]:

1. Pool elegible: jugadores con >= min_minutes, y filtros de rol / liga / edad.
2. Para cada criterio, el percentil del jugador DENTRO del pool (0-1).
   Si el criterio es "bajo", se usa 1 - percentil.
3. Score = media ponderada de esos percentiles.
   - geometric: media geométrica. Si un jugador es pésimo en un criterio, el
     score se hunde aunque sea excelente en otro. Es la semántica de "Y".
   - mean: media aritmética. Compensa: un 99 en una cosa tapa un 10 en otra.

¿Por qué percentiles y no valores crudos? Porque las features tienen escalas
distintas (minutos ~ 3000, % de pase ~ 0.85, regates/90 ~ 2). El percentil
pone todo en la misma escala y además es fácil de explicar ("está en el top 5%").
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from scouting.config import get_settings
from scouting.query.catalog import Catalog, load_catalog
from scouting.query.intent import QueryIntent

DISPLAY_COLUMNS = ["player_name", "team", "competition", "role", "minutes"]


@dataclass
class Recommendation:
    intent: QueryIntent
    ranking: pd.DataFrame          # ordenado por score desc
    pool_size: int
    used_criteria: list = field(default_factory=list)


class PercentileRecommender:
    def __init__(
        self,
        table: pd.DataFrame,
        catalog: Catalog | None = None,
        min_minutes: float | None = None,
        aggregation: str | None = None,
        scope: str | None = None,
    ):
        cfg = get_settings()["recommender"]
        self.table = table
        self.catalog = catalog or load_catalog()
        self.min_minutes = min_minutes if min_minutes is not None else cfg["min_minutes"]
        self.aggregation = aggregation or cfg["aggregation"]
        # pool: percentil contra todos los elegibles ("pierde pocas pelotas" en absoluto)
        # role: percentil contra su mismo rol ("pierde pocas pelotas PARA SER extremo")
        self.scope = scope or cfg.get("percentile_scope", "pool")

    # ------------------------------------------------------------------ pool
    def pool(self, intent: QueryIntent) -> pd.DataFrame:
        df = self.table
        df = df[df["minutes"] >= (intent.min_minutes or self.min_minutes)]
        if intent.roles:
            df = df[df["role"].isin(intent.roles)]
        if intent.competitions:
            df = df[df["competition"].isin(intent.competitions)]
        if intent.max_age is not None or intent.min_age is not None:
            if "age" not in df.columns:
                intent.warnings.append("Se pidió un filtro de edad pero no hay datos de edad (ver data/external).")
            else:
                if intent.max_age is not None:
                    df = df[df["age"] < intent.max_age]
                if intent.min_age is not None:
                    df = df[df["age"] > intent.min_age]
        return df

    # ------------------------------------------------------------------ score
    def recommend(self, intent: QueryIntent, top_k: int | None = None) -> Recommendation:
        top_k = top_k or get_settings()["recommender"]["top_k"]
        pool = self.pool(intent)

        usable = []
        for c in intent.criteria:
            if c.feature not in pool.columns or pool[c.feature].isna().all():
                entry = self.catalog.features.get(c.feature)
                need = entry.requires if entry and entry.requires else c.feature
                msg = f"'{self.catalog.label(c.feature)}' no está disponible con los datos actuales (falta '{need}')."
                if msg not in intent.warnings:
                    intent.warnings.append(msg)
                continue
            usable.append(c)

        out = pool[[c for c in DISPLAY_COLUMNS if c in pool.columns]].copy()
        if pool.empty:
            out["score"] = []
            return Recommendation(intent, out, 0, usable)

        if not usable:
            # Sin criterios entendidos: se ordena por minutos para no devolver ruido.
            out["score"] = pool["minutes"].rank(pct=True)
            return Recommendation(intent, out.sort_values("score", ascending=False).head(top_k), len(pool), usable)

        weights = np.array([c.weight for c in usable], dtype=float)
        pcts = []
        group = pool["role"] if self.scope == "role" else pd.Series(0, index=pool.index)
        group_size = group.map(group.value_counts())
        for c in usable:
            pct = pool[c.feature].groupby(group).rank(pct=True, method="average")
            if c.direction == "low":
                pct = 1 - pct + 1 / group_size
            pct = pct.fillna(0.5)  # dato faltante = neutro
            out[f"{c.feature}"] = pool[c.feature]
            out[f"{c.feature}__pct"] = pct
            pcts.append(pct.to_numpy())
        P = np.vstack(pcts)  # criterios x jugadores

        if self.aggregation == "geometric":
            score = np.exp((weights[:, None] * np.log(np.clip(P, 1e-6, 1))).sum(0) / weights.sum())
        elif self.aggregation == "mean":
            score = (weights[:, None] * P).sum(0) / weights.sum()
        else:
            raise ValueError(f"aggregation desconocida: {self.aggregation}")

        out["score"] = score
        out = out.sort_values("score", ascending=False)
        out.insert(0, "rank", range(1, len(out) + 1))
        return Recommendation(intent, out.head(top_k), len(pool), usable)

    def rank_all(self, intent: QueryIntent) -> pd.Series:
        """Score de TODO el pool (para evaluación). Index = index de la tabla."""
        rec = self.recommend(intent, top_k=10**9)
        return rec.ranking["score"]
