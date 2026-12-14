"""Explicaciones en castellano de lo que hizo el parser y el recomendador.

No calcula nada nuevo: lee el QueryIntent y el ranking que ya devolvió el
modelo y los traduce a texto.
"""

from __future__ import annotations

import pandas as pd

from scouting.data.schema import ROLES
from scouting.query.catalog import Catalog
from scouting.query.intent import Criterion, QueryIntent

DIR_TXT = {"high": "alto (cuanto más, mejor)", "low": "bajo (cuanto menos, mejor)"}


def criterion_reason(c: Criterion, catalog: Catalog) -> str:
    """Por qué el parser eligió esta feature, dirección y peso."""
    label = catalog.label(c.feature)
    if c.method == "keyword":
        how = "una **palabra clave** del catálogo coincidió con el texto"
    else:
        how = (f"ninguna palabra clave coincidió, así que se buscó la frase de ejemplo más parecida "
               f"con **embeddings** (similitud {c.similarity:.2f})")
    parts = [f"«{c.text}» → **{label}** (`{c.feature}`): {how}."]

    entry = catalog.features.get(c.feature)
    neg_words = [t for t in c.text.split() if t in catalog.low_modifiers]
    base_low = entry is not None and c.method == "keyword" and any(
        kw.match(c.text.split()) is not None for kw in entry.keywords_low)
    if neg_words and not base_low:
        parts.append(f"Dirección **{DIR_TXT[c.direction]}**: la cláusula tiene una negación ({', '.join(neg_words)}), "
                     f"así que se invirtió.")
    elif base_low:
        parts.append(f"Dirección **{DIR_TXT[c.direction]}**: la palabra ya implica «poco» (ej. «joven» = edad baja).")
    else:
        parts.append(f"Dirección **{DIR_TXT[c.direction]}**.")
    if c.weight > 1:
        parts.append(f"Peso **×{c.weight:g}**: había una palabra de importancia («sobre todo», «clave»…).")
    return " ".join(parts)


def filters_summary(intent: QueryIntent, min_minutes_default: float) -> list[str]:
    out = []
    if intent.roles:
        out.append("Posiciones: " + ", ".join(f"{r} ({ROLES.get(r, r)})" for r in intent.roles))
    else:
        out.append("Posiciones: todas (la consulta no nombra ninguna)")
    out.append("Ligas: " + (", ".join(intent.competitions) if intent.competitions else "todas"))
    mm = intent.min_minutes or min_minutes_default
    src = "pedido en la consulta" if intent.min_minutes else "valor por defecto"
    out.append(f"Mínimo de minutos: {mm:.0f} ({src})")
    if intent.min_age or intent.max_age:
        out.append(f"Edad: {intent.min_age or '-'} a {intent.max_age or '-'}")
    return out


def pct_phrase(p: float) -> str:
    top = (1 - p) * 100
    if p >= 0.9:
        return f"top {max(top, 1):.0f}%"
    if p >= 0.5:
        return f"percentil {p * 100:.0f}"
    return f"percentil {p * 100:.0f} (flojo)"


def player_explanation(row: pd.Series, criteria: list[Criterion], catalog: Catalog, aggregation: str) -> str:
    """Una o dos frases de por qué este jugador quedó donde quedó."""
    if not criteria:
        return "Sin criterios entendidos: el orden es solo por minutos jugados."
    items = []
    for c in criteria:
        p = row[f"{c.feature}__pct"]
        items.append((p, c, f"{catalog.label(c.feature)}: {pct_phrase(p)}"))
    items.sort(key=lambda x: -x[0])
    best, worst = items[0], items[-1]
    txt = "; ".join(t for _, _, t in items) + "."
    if len(items) > 1:
        if worst[0] < 0.35 and aggregation == "geometric":
            txt += (f" Su punto débil (**{catalog.label(worst[1].feature)}**) le baja mucho el score: "
                    f"la media geométrica castiga fallar en un criterio.")
        elif worst[0] >= 0.7:
            txt += " Cumple bien **todos** los criterios: por eso está arriba."
        else:
            txt += f" Su fuerte es **{catalog.label(best[1].feature)}**."
    return txt


def aggregation_text(aggregation: str, criteria: list[Criterion]) -> str:
    if len(criteria) <= 1:
        return ("Hay un solo criterio, así que el **score es directamente el percentil** del jugador "
                "en esa feature (1 = el mejor del pool).")
    ws = " × ".join(f"p{i + 1}^{c.weight:g}" for i, c in enumerate(criteria))
    tot = sum(c.weight for c in criteria)
    if aggregation == "geometric":
        return (f"Score = **media geométrica ponderada** de los percentiles: ({ws})^(1/{tot:g}). "
                "Funciona como un «Y»: para estar arriba hay que cumplir todos los criterios; "
                "un percentil muy bajo en uno hunde el score.")
    return (f"Score = **media aritmética ponderada** de los percentiles. Compensa: ser excelente en un "
            "criterio puede tapar ser flojo en otro.")
