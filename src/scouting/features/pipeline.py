"""player_match -> player_season con features. Es lo que consume el recomendador."""

from __future__ import annotations

import logging

import pandas as pd

from scouting.config import PLAYER_SEASON_FILE, get_settings, processed_dir
from scouting.data.enrichment import add_player_metadata
from scouting.features.aggregate import aggregate_season
from scouting.features.engineering import FeatureContext, engineer

log = logging.getLogger(__name__)


def build_season_table(player_match: pd.DataFrame) -> pd.DataFrame:
    cfg = get_settings()["features"]
    season = aggregate_season(player_match)
    season = engineer(season, FeatureContext(shrinkage_attempts=cfg["shrinkage_attempts"]))
    season = add_player_metadata(season, cfg["season_reference_date"])
    return season


def build_and_save(player_match: pd.DataFrame) -> pd.DataFrame:
    season = build_season_table(player_match)
    out = processed_dir() / PLAYER_SEASON_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    season.to_parquet(out, index=False)
    log.info("player_season: %d jugadores-temporada, %d columnas -> %s", len(season), season.shape[1], out)
    return season


def load_season_table() -> pd.DataFrame:
    path = processed_dir() / PLAYER_SEASON_FILE
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Corré `scouting build-features` primero.")
    return pd.read_parquet(path)
