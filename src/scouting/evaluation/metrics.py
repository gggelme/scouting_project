"""Métricas de ranking estándar en sistemas de recomendación.

- precision@k: de los k que recomendé, ¿cuántos eran relevantes?
- recall@k:    de todos los relevantes, ¿cuántos aparecen en mis k?
- nDCG@k:      como precision, pero premia que los MÁS relevantes estén ARRIBA.
               1.0 = orden perfecto. Es la métrica más usada en recomendación.
- overlap@k:   |top-k de A ∩ top-k de B| / k. Para comparar dos rankings.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def precision_at_k(recommended: Sequence, relevant: set, k: int) -> float:
    top = list(recommended)[:k]
    return sum(r in relevant for r in top) / k if k else 0.0


def recall_at_k(recommended: Sequence, relevant: set, k: int) -> float:
    top = list(recommended)[:k]
    return sum(r in relevant for r in top) / len(relevant) if relevant else 0.0


def ndcg_at_k(recommended: Sequence, relevance: dict, k: int) -> float:
    """relevance: item -> ganancia (>=0). Los ítems ausentes valen 0."""
    gains = [relevance.get(r, 0.0) for r in list(recommended)[:k]]
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def overlap_at_k(a: Sequence, b: Sequence, k: int) -> float:
    return len(set(list(a)[:k]) & set(list(b)[:k])) / k if k else 0.0


def prf(predicted: set, expected: set) -> tuple[float, float, float]:
    tp = len(predicted & expected)
    p = tp / len(predicted) if predicted else (1.0 if not expected else 0.0)
    r = tp / len(expected) if expected else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f
