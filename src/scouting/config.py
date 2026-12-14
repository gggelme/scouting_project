"""Carga de configuración y rutas del proyecto."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

# src/scouting/config.py -> raíz del proyecto
PROJECT_ROOT = Path(os.environ.get("SCOUTING_ROOT", Path(__file__).resolve().parents[2]))
CONFIG_DIR = PROJECT_ROOT / "config"


@lru_cache
def get_settings() -> dict[str, Any]:
    with open(CONFIG_DIR / "settings.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir() -> Path:
    return PROJECT_ROOT / get_settings()["paths"]["data_dir"]


def interim_dir(provider: str) -> Path:
    """Caché por partido, ya en formato canónico."""
    return data_dir() / "interim" / provider


def processed_dir() -> Path:
    return data_dir() / "processed"


def external_dir() -> Path:
    """Datos que no vienen del proveedor (ej. fechas de nacimiento)."""
    return data_dir() / "external"


PLAYER_MATCH_FILE = "player_match.parquet"
PLAYER_SEASON_FILE = "player_season.parquet"
