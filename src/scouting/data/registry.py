"""Registro de proveedores. Para sumar uno nuevo:

1. Crear `scouting/data/providers/<nombre>/provider.py` con una clase que
   herede de `DataProvider`.
2. Agregarla a `PROVIDERS` acá abajo.
3. Agregar su bloque en `config/settings.yaml` -> providers.<nombre>
   y poner `provider: <nombre>`.
"""

from __future__ import annotations

from scouting.config import get_settings
from scouting.data.base import DataProvider
from scouting.data.providers.statsbomb.provider import StatsBombProvider

PROVIDERS: dict[str, type[DataProvider]] = {
    "statsbomb": StatsBombProvider,
}


def get_provider(name: str | None = None) -> DataProvider:
    settings = get_settings()
    name = name or settings["provider"]
    if name not in PROVIDERS:
        raise KeyError(f"Proveedor desconocido '{name}'. Disponibles: {list(PROVIDERS)}")
    return PROVIDERS[name](**settings["providers"].get(name, {}))
