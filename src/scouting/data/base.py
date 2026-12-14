"""Interfaz que tiene que cumplir cualquier proveedor de datos."""

from __future__ import annotations

from abc import ABC, abstractmethod

import pandas as pd


class DataProvider(ABC):
    """Un proveedor sabe dos cosas:

    1. Qué partidos hay (`list_matches`).
    2. Cómo convertir UN partido a filas del contrato `player_match`
       (`fetch_match_stats`).

    La caché, el paralelismo y la validación los maneja `scouting.data.ingest`,
    así que un proveedor nuevo solo implementa estos dos métodos.
    """

    name: str

    @abstractmethod
    def list_matches(self) -> pd.DataFrame:
        """DataFrame con al menos: match_id (str), competition, season, match_date."""

    @abstractmethod
    def fetch_match_stats(self, match: pd.Series) -> pd.DataFrame:
        """Filas del contrato player_match (ver schema.py) para un partido."""
