"""'Jugadores parecidos a X': similitud coseno en el espacio de features estandarizadas.

Es el otro gran tipo de recomendador (item-to-item). Sirve para reemplazos
("¿quién se parece a Kanté en otra liga?") y también como chequeo de cordura
de las features: si los vecinos de Messi no tienen sentido, algo anda mal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scouting.query.catalog import normalize

# Features de "estilo" (por 90 y porcentajes). No se usan minutos ni edad:
# queremos parecido en CÓMO juega, no en cuánto.
STYLE_FEATURES = [
    "passes_p90", "pass_completion_pct", "progressive_passes_p90", "long_passes_p90", "key_passes_p90",
    "xa_p90", "crosses_p90", "through_balls_p90", "passes_into_box_p90",
    "shots_p90", "npxg_p90", "npxg_per_shot", "box_receptions_p90",
    "dribbles_p90", "dribble_success_pct", "progressive_carries_p90", "carries_into_box_p90", "ball_loss_pct",
    "tackles_p90", "interceptions_p90", "pressures_p90", "high_press_share", "ball_recoveries_p90",
    "clearances_p90", "aerial_win_pct", "aerials_won_p90", "fouls_won_p90",
]


def find_player(table: pd.DataFrame, name: str) -> pd.DataFrame:
    key = normalize(name)
    mask = table["player_name"].map(lambda n: key in normalize(str(n)))
    return table[mask]


def similar_players(
    table: pd.DataFrame,
    player_index,
    top_k: int = 10,
    min_minutes: float = 900,
    same_role: bool = False,
    features: list[str] | None = None,
) -> pd.DataFrame:
    feats = [f for f in (features or STYLE_FEATURES) if f in table.columns]
    pool = table[(table["minutes"] >= min_minutes) | (table.index == player_index)]
    if same_role:
        pool = pool[pool["role"] == table.loc[player_index, "role"]]

    X = pool[feats].astype(float)
    X = (X - X.mean()) / X.std(ddof=0).replace(0, 1)
    X = X.fillna(0.0).to_numpy()
    X = X / np.linalg.norm(X, axis=1, keepdims=True).clip(min=1e-9)
    target = X[pool.index.get_loc(player_index)]

    out = pool[["player_name", "team", "competition", "role", "minutes"]].copy()
    out["similarity"] = X @ target
    out = out.drop(index=player_index).sort_values("similarity", ascending=False)
    return out.head(top_k)
