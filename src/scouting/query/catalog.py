"""Carga del catálogo semántico y utilidades de matching de palabras clave."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import yaml

from scouting.config import CONFIG_DIR


# --------------------------------------------------------------------------- texto
def normalize(text: str) -> str:
    """minúsculas, sin tildes, puntuación de corte como token ','."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = re.sub(r"[,;.:!?]", " , ", text)
    text = re.sub(r"[^a-z0-9, ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class Keyword:
    """Una keyword compilada. "regat*" = prefijo; "pase* larg*" = dos tokens en orden."""

    raw: str
    tokens: tuple[str, ...]

    @classmethod
    def parse(cls, raw: str) -> "Keyword":
        tokens = []
        for part in raw.split():
            star = "*" if part.endswith("*") else ""
            tokens.extend(t + star for t in normalize(part.rstrip("*")).split())
        return cls(raw, tuple(tokens))

    @property
    def specificity(self) -> int:
        return sum(len(t.rstrip("*")) for t in self.tokens)

    @staticmethod
    def _tok_match(kw: str, tok: str) -> bool:
        if kw.endswith("*"):
            return tok.startswith(kw[:-1])
        return tok in (kw, kw + "s", kw + "es")

    def match(self, tokens: list[str], max_gap: int = 3, skip: set[int] | None = None) -> list[int] | None:
        """Índices de los tokens que matchean (en orden), o None."""
        skip = skip or set()
        for start, tok in enumerate(tokens):
            if start in skip or not self._tok_match(self.tokens[0], tok):
                continue
            idx, pos = [start], start
            for kw in self.tokens[1:]:
                nxt = next(
                    (j for j in range(pos + 1, min(pos + 2 + max_gap, len(tokens)))
                     if j not in skip and self._tok_match(kw, tokens[j])),
                    None,
                )
                if nxt is None:
                    break
                idx.append(nxt)
                pos = nxt
            else:
                return idx
        return None


# --------------------------------------------------------------------------- catálogo
@dataclass
class FeatureEntry:
    name: str
    label: str
    keywords: list[Keyword] = field(default_factory=list)
    keywords_low: list[Keyword] = field(default_factory=list)
    phrases: list[str] = field(default_factory=list)
    phrases_low: list[str] = field(default_factory=list)
    requires: str | None = None


@dataclass
class Catalog:
    features: dict[str, FeatureEntry]
    roles: dict[str, list[Keyword]]          # rol -> keywords
    role_groups: dict[str, list[str]]        # keyword raw -> roles
    competitions: dict[str, list[Keyword]]
    unsupported: list[tuple[list[Keyword], str]]
    low_modifiers: set[str]
    not_negation: list[Keyword]
    important: list[Keyword]
    stopwords: set[str]

    def label(self, feature: str) -> str:
        return self.features[feature].label if feature in self.features else feature


def _kws(items: list[str] | None) -> list[Keyword]:
    return [Keyword.parse(str(x)) for x in items or []]


@lru_cache
def load_catalog(path: Path | None = None) -> Catalog:
    path = path or CONFIG_DIR / "feature_catalog.yaml"
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    features = {
        name: FeatureEntry(
            name=name,
            label=spec.get("label", name),
            keywords=_kws(spec.get("keywords")),
            keywords_low=_kws(spec.get("keywords_low")),
            phrases=spec.get("phrases", []),
            phrases_low=spec.get("phrases_low", []),
            requires=spec.get("requires"),
        )
        for name, spec in raw["features"].items()
    }
    return Catalog(
        features=features,
        roles={r: _kws(k) for r, k in raw["roles"].items()},
        role_groups={k: v for k, v in raw.get("role_groups", {}).items()},
        competitions={c: _kws(k) for c, k in raw["competitions"].items()},
        unsupported=[(_kws(u["keywords"]), u["message"]) for u in raw.get("unsupported", [])],
        low_modifiers={normalize(m) for m in raw["modifiers"]["low"]},
        not_negation=_kws(raw["modifiers"].get("not_negation")),
        important=_kws(raw["modifiers"].get("important")),
        stopwords={normalize(s) for s in raw.get("stopwords", [])},
    )
