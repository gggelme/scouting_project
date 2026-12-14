"""player_match (canónico) -> player_season: una fila por jugador y competición."""

from __future__ import annotations

import pandas as pd

from scouting.data.schema import STAT_COLUMNS

KEYS = ["provider", "competition", "season", "player_id"]


def aggregate_season(pm: pd.DataFrame) -> pd.DataFrame:
    pm = pm[pm["minutes"] > 0]
    stats = [c for c in STAT_COLUMNS if c in pm.columns]

    # min_count=1: si TODOS los partidos tienen NaN (el proveedor no tiene el
    # dato) la suma queda NaN en vez de 0, para no inventar ceros.
    agg = pm.groupby(KEYS, observed=True)[["minutes", *stats]].sum(min_count=1)
    agg["matches"] = pm.groupby(KEYS, observed=True)["match_id"].nunique()
    agg["starts"] = pm.groupby(KEYS, observed=True)["started"].sum()

    # Nombre más reciente, y equipo/rol donde más minutos jugó.
    last = pm.sort_values("match_date").groupby(KEYS, observed=True)["player_name"].last()
    agg["player_name"] = last
    for col in ("team", "role"):
        mins = pm.groupby([*KEYS, col], observed=True)["minutes"].sum().reset_index()
        top = mins.sort_values("minutes").groupby(KEYS, observed=True).tail(1).set_index(KEYS)
        agg[col] = top[col]
        if col == "role":
            agg["role_share"] = top["minutes"] / agg["minutes"]

    # Partidos jugados por el equipo (para saber qué % de minutos jugó).
    team_matches = pm.groupby(["provider", "competition", "season", "team"], observed=True)["match_id"].nunique()
    agg = agg.reset_index()
    agg["team_matches"] = agg.set_index(["provider", "competition", "season", "team"]).index.map(team_matches).values

    front = [*KEYS, "player_name", "team", "role", "role_share", "minutes", "matches", "starts", "team_matches"]
    return agg[front + stats]
