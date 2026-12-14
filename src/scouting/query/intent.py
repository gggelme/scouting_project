"""Representación estructurada de una consulta: lo que el parser entendió."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Direction = Literal["high", "low"]


@dataclass
class Criterion:
    feature: str            # nombre de columna en player_season
    direction: Direction    # high = cuanto más mejor, low = cuanto menos mejor
    weight: float = 1.0
    text: str = ""          # fragmento de la consulta que lo originó
    method: str = ""        # keyword | embedding
    similarity: float | None = None


@dataclass
class QueryIntent:
    query: str
    criteria: list[Criterion] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    competitions: list[str] = field(default_factory=list)
    min_minutes: float | None = None
    min_age: float | None = None
    max_age: float | None = None
    unmatched: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def add(self, c: Criterion) -> None:
        """Si la misma feature aparece dos veces, se queda la de mayor peso."""
        for i, old in enumerate(self.criteria):
            if old.feature == c.feature:
                if c.weight > old.weight:
                    self.criteria[i] = c
                return
        self.criteria.append(c)

    def pairs(self) -> set[tuple[str, str]]:
        return {(c.feature, c.direction) for c in self.criteria}
