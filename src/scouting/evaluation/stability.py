"""Estabilidad (confiabilidad) de las features: split-half.

Pregunta: ¿la feature mide algo del JUGADOR o es ruido de la muestra?

Método: para cada jugador se reparten sus partidos en dos mitades alternadas
(1°, 3°, 5°... vs 2°, 4°, 6°...), se calculan las features en cada mitad y se
correlacionan (Spearman) entre mitades.

- r alto (> 0.7): la feature es un rasgo estable del jugador. Buena para recomendar.
- r bajo (< 0.4): mayormente ruido. Recomendar por eso es casi tirar una moneda.
- reliability (Spearman-Brown) = 2r / (1 + r): estimación para la temporada completa.

Se calcula DENTRO de cada rol y se promedia, porque entre roles cualquier cosa
parece estable (un central siempre despeja más que un extremo) y eso infla el número.

Es la herramienta principal para el feature engineering: si creás una feature
nueva, mirá su estabilidad antes de usarla.
"""

from __future__ import annotations

import pandas as pd

from scouting.features.aggregate import KEYS, aggregate_season
from scouting.features.engineering import FeatureContext, engineer


def split_half_tables(pm: pd.DataFrame, ctx: FeatureContext | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    pm = pm[pm["minutes"] > 0].sort_values("match_date")
    order = pm.groupby(KEYS, observed=True).cumcount()
    halves = [engineer(aggregate_season(pm[order % 2 == h]), ctx) for h in (0, 1)]
    return halves[0], halves[1]


def feature_stability(
    pm: pd.DataFrame,
    features: list[str],
    min_minutes_half: float = 450,
    ctx: FeatureContext | None = None,
) -> pd.DataFrame:
    a, b = split_half_tables(pm, ctx)
    merged = a.merge(b, on=KEYS, suffixes=("_a", "_b"))
    merged = merged[(merged["minutes_a"] >= min_minutes_half) & (merged["minutes_b"] >= min_minutes_half)]

    rows = []
    for f in features:
        if f"{f}_a" not in merged.columns:
            continue
        overall = merged[f"{f}_a"].corr(merged[f"{f}_b"], method="spearman")
        by_role = []
        for _, g in merged.groupby("role_a"):
            # (features constantes dentro de un rol, ej. % atajadas en no-arqueros, se saltean)
            if len(g) >= 20 and g[f"{f}_a"].nunique() > 1 and g[f"{f}_b"].nunique() > 1:
                by_role.append((g[f"{f}_a"].corr(g[f"{f}_b"], method="spearman"), len(g)))
        within = sum(r * n for r, n in by_role) / sum(n for _, n in by_role) if by_role else float("nan")
        rows.append(
            {
                "feature": f,
                "r_overall": overall,
                "r_within_role": within,
                "reliability_full_season": 2 * within / (1 + within) if within == within else float("nan"),
                "n_players": len(merged),
            }
        )
    return pd.DataFrame(rows).sort_values("r_within_role", ascending=False)
