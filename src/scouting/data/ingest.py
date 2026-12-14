"""Ingesta genérica: recorre partidos de un proveedor, cachea y valida.

La caché es un parquet por partido en data/interim/<proveedor>/ ya en formato
canónico. Si la descarga se corta, al volver a correr solo baja lo que falta.
"""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from tqdm import tqdm

from scouting.config import PLAYER_MATCH_FILE, get_settings, interim_dir, processed_dir
from scouting.data.base import DataProvider
from scouting.data.registry import get_provider
from scouting.data.schema import validate_player_match

log = logging.getLogger(__name__)


def ingest(provider: DataProvider | None = None, limit: int | None = None, max_workers: int | None = None) -> pd.DataFrame:
    provider = provider or get_provider()
    cache = interim_dir(provider.name)
    cache.mkdir(parents=True, exist_ok=True)
    max_workers = max_workers or get_settings()["providers"].get(provider.name, {}).get("max_workers", 4)

    matches = provider.list_matches()
    if limit:
        # Muestra estratificada por competición, útil para probar rápido.
        matches = matches.groupby("competition", group_keys=False).head(max(limit // matches["competition"].nunique(), 1))
    pending = matches[~matches["match_id"].map(lambda m: (cache / f"{m}.parquet").exists())]
    log.info("%d partidos, %d ya en caché, %d por bajar", len(matches), len(matches) - len(pending), len(pending))

    def _work(row: pd.Series) -> str:
        df = validate_player_match(provider.fetch_match_stats(row))
        df.to_parquet(cache / f"{row['match_id']}.parquet", index=False)
        return row["match_id"]

    failures: list[tuple[str, Exception]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(_work, row): row["match_id"] for _, row in pending.iterrows()}
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"Ingesta {provider.name}"):
            try:
                fut.result()
            except Exception as exc:  # un partido roto no frena la ingesta
                failures.append((futures[fut], exc))
    for mid, exc in failures:
        log.warning("Falló el partido %s: %s", mid, exc)

    return consolidate(provider.name, matches["match_id"].tolist())


def consolidate(provider_name: str, match_ids: list[str] | None = None) -> pd.DataFrame:
    """Une la caché por partido en data/processed/player_match.parquet."""
    cache = interim_dir(provider_name)
    files = sorted(cache.glob("*.parquet"))
    if match_ids is not None:
        wanted = set(match_ids)
        files = [f for f in files if f.stem in wanted]
    if not files:
        raise FileNotFoundError(f"No hay partidos en caché en {cache}. Corré `scouting ingest` primero.")
    df = validate_player_match(pd.concat((pd.read_parquet(f) for f in files), ignore_index=True))
    out = processed_dir() / PLAYER_MATCH_FILE
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    log.info("player_match: %d filas, %d partidos -> %s", len(df), df["match_id"].nunique(), out)
    return df


def load_player_match() -> pd.DataFrame:
    path = processed_dir() / PLAYER_MATCH_FILE
    if not path.exists():
        raise FileNotFoundError(f"No existe {path}. Corré `scouting ingest` primero.")
    return pd.read_parquet(path)
