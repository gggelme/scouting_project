"""Metadatos de jugadores que NO vienen del proveedor de eventos.

StatsBomb open data no trae fecha de nacimiento, así que "joven" no se puede
responder solo con esa fuente. Este módulo lee un CSV opcional:

    data/external/player_metadata.csv
    columnas: player_id, birth_date (YYYY-MM-DD)   [player_name opcional, solo de referencia]

Con `scouting export-players` se genera una plantilla con todos los jugadores
para completarla (a mano, o cruzando con otra fuente como Transfermarkt).
Si el archivo no existe, la columna `age` simplemente no se crea y el parser
de consultas avisa que la edad no está disponible.
"""

from __future__ import annotations

import logging

import pandas as pd

from scouting.config import external_dir

log = logging.getLogger(__name__)
METADATA_FILE = "player_metadata.csv"


def add_player_metadata(season: pd.DataFrame, reference_date: str) -> pd.DataFrame:
    path = external_dir() / METADATA_FILE
    if not path.exists():
        return season
    meta = pd.read_csv(path, dtype={"player_id": "string"})
    if "birth_date" not in meta.columns:
        log.warning("%s no tiene columna birth_date; se ignora", path)
        return season
    meta = meta.dropna(subset=["birth_date"]).drop_duplicates("player_id")
    birth = pd.to_datetime(meta.set_index("player_id")["birth_date"], errors="coerce")
    out = season.copy()
    out["birth_date"] = out["player_id"].map(birth)
    out["age"] = (pd.Timestamp(reference_date) - out["birth_date"]).dt.days / 365.25
    log.info("Edad disponible para %d/%d jugadores", out["age"].notna().sum(), len(out))
    return out


def export_player_template(season: pd.DataFrame) -> str:
    path = external_dir() / METADATA_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    template = season[["player_id", "player_name", "team", "competition"]].drop_duplicates("player_id").copy()
    if path.exists():  # no pisar lo que ya se cargó
        existing = pd.read_csv(path, dtype={"player_id": "string"})
        template = template.merge(existing[["player_id", "birth_date"]], on="player_id", how="left")
    else:
        template["birth_date"] = ""
    template.to_csv(path, index=False)
    return str(path)
