"""Parsers: texto libre -> QueryIntent.

Hay tres, con la misma interfaz, para poder compararlos con `scouting evaluate parser`:

- KeywordParser:   reglas con el vocabulario de feature_catalog.yaml. Preciso,
                   predecible, pero solo entiende lo que está escrito.
- EmbeddingParser: convierte cada cláusula en un vector (sentence-transformers
                   multilingüe) y busca la frase de ejemplo del catálogo más
                   parecida (similitud coseno). Entiende paráfrasis
                   ("se saca rivales de encima" ~ "regatea"), pero puede
                   confundir conceptos cercanos.
- HybridParser:    keywords primero; si una cláusula no matchea, embeddings.

En todos, la DIRECCIÓN (alto/bajo) se decide igual: dirección base de la
keyword/frase, invertida si la cláusula tiene negación ("poco", "no", "sin").
Los embeddings son malos distinguiendo "pierde mucho" de "pierde poco"
(los dos vectores quedan muy cerca), por eso la negación se resuelve con reglas.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

import numpy as np

from scouting.config import get_settings
from scouting.query.catalog import Catalog, load_catalog, normalize
from scouting.query.intent import Criterion, QueryIntent
from scouting.query.preprocess import Clause, preprocess

log = logging.getLogger(__name__)


def _flip(direction: str, negated: bool) -> str:
    if not negated:
        return direction
    return "low" if direction == "high" else "high"


class QueryParser(ABC):
    name = "base"

    def __init__(self, catalog: Catalog | None = None):
        self.catalog = catalog or load_catalog()

    def parse(self, query: str) -> QueryIntent:
        pre = preprocess(query, self.catalog)
        intent = QueryIntent(
            query=query,
            roles=pre.roles,
            competitions=pre.competitions,
            min_minutes=pre.min_minutes,
            min_age=pre.min_age,
            max_age=pre.max_age,
        )
        for clause in pre.clauses:
            msg = self._unsupported(clause)
            if msg:
                intent.warnings.append(f"'{clause.text}': {msg}")
                continue
            crits = self.match_clause(clause)
            if not crits:
                intent.unmatched.append(clause.text)
            for crit in crits:
                intent.add(crit)
        return intent

    def _unsupported(self, clause: Clause) -> str | None:
        """Guardarraíl común: conceptos que la fuente no puede medir."""
        for kws, message in self.catalog.unsupported:
            if any(kw.match(clause.tokens) is not None for kw in kws):
                return message
        return None

    @abstractmethod
    def match_clause(self, clause: Clause) -> list[Criterion]:
        """Criterios que expresa una cláusula (lista vacía si no entendió nada)."""


# --------------------------------------------------------------------------- keywords
class KeywordParser(QueryParser):
    name = "keyword"

    def match_clause(self, clause: Clause) -> list[Criterion]:
        # Todos los matches, del más específico al menos, sin que compartan tokens:
        # "pase largo" le gana a "pase"; "pibe con llegada al gol" da edad Y goles.
        candidates = []
        for name, entry in self.catalog.features.items():
            for kws, base in ((entry.keywords, "high"), (entry.keywords_low, "low")):
                for kw in kws:
                    if (idx := kw.match(clause.tokens)) is not None:
                        candidates.append((kw.specificity, name, base, set(idx)))
        used: set[int] = set()
        out: list[Criterion] = []
        for _, feature, base, idx in sorted(candidates, key=lambda c: -c[0]):
            if idx & used or any(c.feature == feature for c in out):
                continue
            used |= idx
            out.append(Criterion(feature, _flip(base, clause.negated), clause.weight, clause.text, "keyword"))
        return out


# --------------------------------------------------------------------------- embeddings
class EmbeddingParser(QueryParser):
    name = "embedding"

    def __init__(self, catalog: Catalog | None = None, model_name: str | None = None, threshold: float | None = None):
        super().__init__(catalog)
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:  # pragma: no cover
            raise ImportError("Falta el extra de embeddings: `uv sync --extra embeddings`") from exc
        cfg = get_settings()["query"]
        self.threshold = threshold if threshold is not None else cfg["similarity_threshold"]
        self.model = SentenceTransformer(model_name or cfg["embedding_model"])

        self.anchor_meta: list[tuple[str, str]] = []  # (feature, dirección base)
        texts: list[str] = []
        for name, entry in self.catalog.features.items():
            for phrases, base in ((entry.phrases, "high"), (entry.phrases_low, "low")):
                for p in phrases:
                    texts.append(normalize(p))
                    self.anchor_meta.append((name, base))
        self.anchor_texts = texts
        self.anchors = self._embed(texts)

    def _embed(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def similarities(self, text: str) -> np.ndarray:
        return self.anchors @ self._embed([text])[0]

    def match_clause(self, clause: Clause) -> list[Criterion]:
        # Para el vector, la negación se saca: si no, "pierde poco" y "no pierde"
        # se alejan de la frase ancla sin que eso signifique otra feature.
        text = " ".join(t for t in clause.content if t not in self.catalog.low_modifiers) or clause.content_text
        sims = self.similarities(text)
        i = int(np.argmax(sims))
        if sims[i] < self.threshold:
            return []
        feature, base = self.anchor_meta[i]
        return [Criterion(feature, _flip(base, clause.negated), clause.weight, clause.text, "embedding", float(sims[i]))]


# --------------------------------------------------------------------------- híbrido
class HybridParser(QueryParser):
    name = "hybrid"

    def __init__(self, catalog: Catalog | None = None, **embedding_kwargs):
        super().__init__(catalog)
        self.keyword = KeywordParser(self.catalog)
        self.embedding = EmbeddingParser(self.catalog, **embedding_kwargs)

    def match_clause(self, clause: Clause) -> list[Criterion]:
        return self.keyword.match_clause(clause) or self.embedding.match_clause(clause)


# --------------------------------------------------------------------------- fábrica
def embeddings_available() -> bool:
    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        return False
    return True


def get_parser(name: str | None = None) -> QueryParser:
    name = name or get_settings()["query"]["parser"]
    if name == "auto":
        name = "hybrid" if embeddings_available() else "keyword"
    parsers = {"keyword": KeywordParser, "embedding": EmbeddingParser, "hybrid": HybridParser}
    if name not in parsers:
        raise KeyError(f"Parser desconocido '{name}'. Opciones: {list(parsers)} o auto")
    return parsers[name]()
