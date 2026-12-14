"""Preprocesamiento común a todos los parsers.

Pasos:
1. Normalizar texto.
2. Extraer filtros numéricos con regex ("más de 2000 minutos", "sub 23").
3. Extraer roles ("lateral", "nueve") y ligas ("premier") y sacarlos del texto.
4. Partir lo que queda en cláusulas ("regatee mucho", "pierda poco balón").
5. Por cláusula: negación (invierte dirección) e importancia (peso x2).

Los parsers (keyword / embedding) solo deciden qué feature corresponde a cada
cláusula; todo lo demás se resuelve acá, así se comparan en igualdad de
condiciones.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from scouting.query.catalog import Catalog, Keyword, normalize

SPLIT_TOKENS = {",", "y", "e", "que", "pero", "ademas", "tambien", "aunque"}

MIN_MINUTES_RE = re.compile(r"\b(?:mas de|al menos|minimo|por lo menos|arriba de)\s+(\d{3,4})\s+minutos?\b")
MAX_AGE_RE = re.compile(r"\b(?:sub\s?(\d{2})|(?:menor(?:es)? de|menos de|por debajo de)\s+(\d{2})\s+anos)\b")
MIN_AGE_RE = re.compile(r"\b(?:mayor(?:es)? de|mas de)\s+(\d{2})\s+anos\b")


@dataclass
class Clause:
    tokens: list[str]           # todos los tokens (para keywords: "lo pasan", "le roban")
    content: list[str]          # sin stopwords (para embeddings)
    negated: bool = False
    weight: float = 1.0

    @property
    def text(self) -> str:
        return " ".join(self.tokens)

    @property
    def content_text(self) -> str:
        return " ".join(self.content)


@dataclass
class Preprocessed:
    clauses: list[Clause] = field(default_factory=list)
    roles: list[str] = field(default_factory=list)
    competitions: list[str] = field(default_factory=list)
    min_minutes: float | None = None
    min_age: float | None = None
    max_age: float | None = None


def _extract(tokens: list[str], table: dict[str, list[Keyword]], consumed: set[int]) -> list[str]:
    """Matchea keywords contiguas, de la más específica a la menos, sin solaparse."""
    candidates = [(kw.specificity, key, kw) for key, kws in table.items() for kw in kws]
    found: list[str] = []
    for _, key, kw in sorted(candidates, key=lambda x: -x[0]):
        while (idx := kw.match(tokens, max_gap=0, skip=consumed)) is not None:
            consumed.update(idx)
            if key not in found:
                found.append(key)
    return found


def preprocess(query: str, catalog: Catalog) -> Preprocessed:
    text = normalize(query)
    out = Preprocessed()

    if m := MIN_MINUTES_RE.search(text):
        out.min_minutes = float(m.group(1))
        text = text.replace(m.group(0), " , ")
    if m := MAX_AGE_RE.search(text):
        out.max_age = float(m.group(1) or m.group(2))
        text = text.replace(m.group(0), " , ")
    if m := MIN_AGE_RE.search(text):
        out.min_age = float(m.group(1))
        text = text.replace(m.group(0), " , ")

    tokens = text.split()
    consumed: set[int] = set()
    role_table = dict(catalog.roles)
    group_table = {k: [Keyword.parse(k)] for k in catalog.role_groups}
    out.roles = _extract(tokens, role_table, consumed)
    for g in _extract(tokens, group_table, consumed):
        out.roles += [r for r in catalog.role_groups[g] if r not in out.roles]
    out.competitions = _extract(tokens, catalog.competitions, consumed)

    # Partir en cláusulas lo que no se consumió
    current: list[str] = []
    raw_clauses: list[list[str]] = []
    for i, tok in enumerate(tokens):
        if i in consumed:
            continue
        if tok in SPLIT_TOKENS:
            raw_clauses.append(current)
            current = []
        else:
            current.append(tok)
    raw_clauses.append(current)

    carry_importance = False
    for toks in raw_clauses:
        imp_idx: set[int] = set()
        for kw in catalog.important:
            if (idx := kw.match(toks, max_gap=0)) is not None:
                imp_idx.update(idx)
        content = [t for i, t in enumerate(toks) if t not in catalog.stopwords and i not in imp_idx]
        if not content:
            # "sobre todo, que cuide la pelota": la importancia pasa a la cláusula siguiente
            carry_importance |= bool(imp_idx)
            continue
        important = bool(imp_idx) or carry_importance
        carry_importance = False
        neutral: set[int] = set()
        for kw in catalog.not_negation:
            if (idx := kw.match(toks, max_gap=0)) is not None:
                neutral.update(idx)
        negated = any(t in catalog.low_modifiers for i, t in enumerate(toks) if i not in neutral)
        clean = [t for i, t in enumerate(toks)
                 if i not in imp_idx and (t not in catalog.stopwords or t in catalog.low_modifiers)]
        out.clauses.append(Clause(toks, clean, negated=negated, weight=2.0 if important else 1.0))
    return out
