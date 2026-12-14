"""Contrato canónico de datos: la tabla `player_match`.

Esta es LA frontera entre "de dónde vienen los datos" y "qué hacemos con ellos".
Cualquier proveedor (StatsBomb open data, una API paga, un CSV de Wyscout...)
tiene que producir un DataFrame con una fila por jugador-partido y estas
columnas. Todo lo que está aguas abajo (features, recomendador, evaluación)
solo conoce este contrato.

Reglas:
- Las columnas de identidad son obligatorias.
- Las columnas de estadísticas también deben existir, pero pueden ser NaN si
  el proveedor no tiene ese dato (ej. un proveedor sin xG). Las features que
  dependan de ellas quedan marcadas como "no disponibles" y el parser de
  consultas avisa en vez de romperse.
- Se permiten columnas extra (específicas del proveedor); se ignoran.
"""

from __future__ import annotations

import pandas as pd

# Roles canónicos. Cada proveedor mapea sus posiciones a estos.
ROLES: dict[str, str] = {
    "GK": "Arquero",
    "CB": "Defensor central",
    "FB": "Lateral / carrilero",
    "DM": "Volante central / pivote",
    "CM": "Mediocampista interior",
    "AM": "Enganche / mediapunta",
    "W": "Extremo / volante por afuera",
    "ST": "Delantero centro",
}

ID_COLUMNS: dict[str, str] = {
    "provider": "Nombre del proveedor de datos",
    "competition": "Nombre de la competición",
    "season": "Temporada (ej. 2015/2016)",
    "match_id": "Identificador del partido (string)",
    "match_date": "Fecha del partido",
    "team": "Equipo del jugador",
    "player_id": "Identificador del jugador (string, único dentro del proveedor)",
    "player_name": "Nombre para mostrar",
    "role": "Rol canónico jugado más tiempo en el partido (ver ROLES)",
    "minutes": "Minutos jugados",
    "started": "Fue titular",
}

STAT_COLUMNS: dict[str, str] = {
    # Pase
    "passes": "Pases intentados (sin laterales)",
    "passes_completed": "Pases completados",
    "long_passes": "Pases largos (>= 32 yardas) intentados",
    "long_passes_completed": "Pases largos completados",
    "progressive_passes": "Pases completados que acercan la pelota al arco >= 25% y >= 10 yardas",
    "passes_into_final_third": "Pases completados que entran al último tercio",
    "passes_into_box": "Pases completados que entran al área rival",
    "key_passes": "Pases que terminan en remate",
    "assists": "Asistencias de gol",
    "xa": "Expected assists: suma del xG de los remates asistidos",
    "crosses": "Centros intentados",
    "crosses_completed": "Centros completados",
    "through_balls": "Pases filtrados",
    # Remate
    "shots": "Remates",
    "shots_on_target": "Remates al arco",
    "goals": "Goles (sin goles en contra)",
    "np_goals": "Goles sin penales",
    "xg": "Expected goals",
    "npxg": "Expected goals sin penales",
    # Conducción y regate
    "dribbles": "Regates intentados",
    "dribbles_completed": "Regates exitosos",
    "carries": "Conducciones",
    "progressive_carries": "Conducciones que acercan la pelota al arco >= 25% y >= 5 yardas",
    "carry_distance": "Distancia total conducida (yardas)",
    "carries_into_final_third": "Conducciones que entran al último tercio",
    "carries_into_box": "Conducciones que entran al área rival",
    "receptions": "Recepciones de pase exitosas",
    "box_receptions": "Recepciones dentro del área rival",
    # Pérdidas
    "dispossessed": "Veces que le robaron la pelota",
    "miscontrols": "Malos controles",
    # Defensa
    "tackles": "Entradas / quites intentados",
    "tackles_won": "Entradas ganadas",
    "interceptions": "Intercepciones",
    "blocks": "Bloqueos",
    "clearances": "Despejes",
    "pressures": "Presiones al poseedor",
    "pressures_high": "Presiones en el último tercio",
    "ball_recoveries": "Recuperaciones",
    "aerials_won": "Duelos aéreos ganados",
    "aerials_lost": "Duelos aéreos perdidos",
    "dribbled_past": "Veces que lo pasaron en un regate",
    "errors": "Errores que terminan en remate rival",
    # Disciplina
    "fouls_committed": "Faltas cometidas",
    "fouls_won": "Faltas recibidas",
    "yellow_cards": "Amarillas",
    "red_cards": "Rojas (incluye doble amarilla)",
    # Arquero
    "gk_saves": "Atajadas",
    "gk_shots_faced": "Remates al arco enfrentados",
    "gk_goals_conceded": "Goles recibidos",
}

ALL_COLUMNS = list(ID_COLUMNS) + list(STAT_COLUMNS)


class SchemaError(ValueError):
    pass


def validate_player_match(df: pd.DataFrame) -> pd.DataFrame:
    """Valida el contrato y normaliza tipos. Devuelve el df con columnas ordenadas."""
    missing = [c for c in ALL_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"Faltan columnas del contrato player_match: {missing}")

    bad_roles = set(df["role"].dropna()) - set(ROLES)
    if bad_roles:
        raise SchemaError(f"Roles no canónicos: {bad_roles}. Usar {list(ROLES)}")

    out = df.copy()
    for c in ("provider", "competition", "season", "match_id", "team", "player_id", "player_name", "role"):
        out[c] = out[c].astype("string")
    out["match_date"] = pd.to_datetime(out["match_date"])
    out["started"] = out["started"].astype(bool)
    for c in ["minutes", *STAT_COLUMNS]:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")

    if out.duplicated(["provider", "match_id", "player_id"]).any():
        raise SchemaError("Hay filas duplicadas (provider, match_id, player_id)")
    if (out["minutes"] < 0).any():
        raise SchemaError("Minutos negativos")

    extras = [c for c in out.columns if c not in ALL_COLUMNS]
    return out[ALL_COLUMNS + extras]
