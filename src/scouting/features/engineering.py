"""Feature engineering sobre la tabla player_season.

Cómo sumar una feature nueva: escribir una función que reciba el DataFrame
de temporada y devuelva una Serie, y decorarla con `@feature(...)`.

    @feature("goles_cabeza_p90", "Goles de cabeza cada 90'")
    def _(df, ctx):
        return per90(df, "head_goals")

Después, para que se pueda pedir en lenguaje natural, agregarla a
config/feature_catalog.yaml con frases de ejemplo.

Las funciones se ejecutan en el orden en que están definidas, así que una
feature puede usar otra definida antes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class FeatureContext:
    shrinkage_attempts: float = 10.0


@dataclass
class FeatureDef:
    name: str
    description: str
    fn: Callable[[pd.DataFrame, FeatureContext], pd.Series]


REGISTRY: list[FeatureDef] = []


def feature(name: str, description: str):
    def deco(fn):
        REGISTRY.append(FeatureDef(name, description, fn))
        return fn

    return deco


# --------------------------------------------------------------------------- helpers
def per90(df: pd.DataFrame, col: str) -> pd.Series:
    return df[col] / df["minutes"] * 90


def shrunk_rate(df: pd.DataFrame, num: str | pd.Series, den: str | pd.Series, k: float) -> pd.Series:
    """Porcentaje con suavizado bayesiano (empirical Bayes "light").

    rate = (éxitos + k * media_global) / (intentos + k)

    Con muchos intentos queda igual al porcentaje real; con pocos, se acerca a
    la media. Así un 2/2 no aparece como "el mejor regateador de Europa".
    """
    n = df[num] if isinstance(num, str) else num
    d = df[den] if isinstance(den, str) else den
    prior = n.sum() / d.sum() if d.sum() else np.nan
    return (n + k * prior) / (d + k)


# Conteos que se pasan automáticamente a "cada 90 minutos".
PER90 = [
    "passes", "progressive_passes", "passes_into_final_third", "passes_into_box", "key_passes",
    "assists", "xa", "crosses", "through_balls", "long_passes",
    "shots", "shots_on_target", "goals", "np_goals", "xg", "npxg",
    "dribbles", "dribbles_completed", "carries", "progressive_carries", "carry_distance",
    "carries_into_final_third", "carries_into_box", "receptions", "box_receptions",
    "dispossessed", "miscontrols",
    "tackles", "tackles_won", "interceptions", "blocks", "clearances", "pressures", "pressures_high",
    "ball_recoveries", "aerials_won", "dribbled_past", "errors",
    "fouls_committed", "fouls_won", "gk_saves",
]


def _register_per90() -> None:
    for col in PER90:
        feature(f"{col}_p90", f"{col} cada 90 minutos")(lambda df, ctx, c=col: per90(df, c))


_register_per90()


# --------------------------------------------------------------------------- volumen / disponibilidad
@feature("minutes_share", "% de los minutos posibles de su equipo que jugó")
def _(df, ctx):
    return df["minutes"] / (df["team_matches"] * 90)


# --------------------------------------------------------------------------- eficiencia (suavizada)
@feature("pass_completion_pct", "% de pases completados")
def _(df, ctx):
    return shrunk_rate(df, "passes_completed", "passes", ctx.shrinkage_attempts * 3)


@feature("long_pass_completion_pct", "% de pases largos completados")
def _(df, ctx):
    return shrunk_rate(df, "long_passes_completed", "long_passes", ctx.shrinkage_attempts)


@feature("cross_completion_pct", "% de centros completados")
def _(df, ctx):
    return shrunk_rate(df, "crosses_completed", "crosses", ctx.shrinkage_attempts)


@feature("dribble_success_pct", "% de regates exitosos")
def _(df, ctx):
    return shrunk_rate(df, "dribbles_completed", "dribbles", ctx.shrinkage_attempts)


@feature("tackle_success_pct", "% de entradas ganadas")
def _(df, ctx):
    return shrunk_rate(df, "tackles_won", "tackles", ctx.shrinkage_attempts)


@feature("aerial_win_pct", "% de duelos aéreos ganados")
def _(df, ctx):
    return shrunk_rate(df, "aerials_won", df["aerials_won"] + df["aerials_lost"], ctx.shrinkage_attempts)


@feature("shot_on_target_pct", "% de remates al arco")
def _(df, ctx):
    return shrunk_rate(df, "shots_on_target", "shots", ctx.shrinkage_attempts)


@feature("save_pct", "% de remates al arco atajados (arqueros)")
def _(df, ctx):
    return shrunk_rate(df, "gk_saves", "gk_shots_faced", ctx.shrinkage_attempts)


# --------------------------------------------------------------------------- compuestas
@feature("npxg_per_shot", "Calidad media de sus remates (npxG por remate)")
def _(df, ctx):
    non_pen_shots = df["shots"]  # aproximación: los penales son pocos
    return shrunk_rate(df, "npxg", non_pen_shots, ctx.shrinkage_attempts)


@feature("finishing_p90", "Goles por encima de lo esperado (np_goals - npxG) cada 90'")
def _(df, ctx):
    return (df["np_goals"] - df["npxg"]) / df["minutes"] * 90


@feature("npxg_xa_p90", "Contribución ofensiva esperada: npxG + xA cada 90'")
def _(df, ctx):
    return df["npxg_p90"] + df["xa_p90"]


@feature("progressive_actions_p90", "Pases + conducciones progresivas cada 90'")
def _(df, ctx):
    return df["progressive_passes_p90"] + df["progressive_carries_p90"]


@feature("ball_actions", "Acciones con pelota (pases, conducciones, remates, regates, pérdidas)")
def _(df, ctx):
    return df[["passes", "carries", "shots", "dribbles", "miscontrols", "dispossessed"]].sum(axis=1)


@feature("ball_losses", "Pérdidas: robos + malos controles + regates fallidos")
def _(df, ctx):
    return df["dispossessed"] + df["miscontrols"] + (df["dribbles"] - df["dribbles_completed"])


@feature("ball_losses_p90", "Pérdidas cada 90'")
def _(df, ctx):
    return per90(df, "ball_losses")


@feature("ball_loss_pct", "% de sus acciones con pelota que terminan en pérdida")
def _(df, ctx):
    # Relativo al volumen: alguien que toca mucho pierde más en absoluto.
    return shrunk_rate(df, "ball_losses", "ball_actions", ctx.shrinkage_attempts * 5)


@feature("defensive_actions_p90", "Entradas + intercepciones + bloqueos + recuperaciones cada 90'")
def _(df, ctx):
    return (df["tackles"] + df["interceptions"] + df["blocks"] + df["ball_recoveries"]) / df["minutes"] * 90


@feature("high_press_share", "% de sus presiones que ocurren en el último tercio")
def _(df, ctx):
    return shrunk_rate(df, "pressures_high", "pressures", ctx.shrinkage_attempts)


@feature("cards_p90", "Tarjetas (amarillas + 2*rojas) cada 90'")
def _(df, ctx):
    return (df["yellow_cards"] + 2 * df["red_cards"]) / df["minutes"] * 90


# --------------------------------------------------------------------------- API
def engineer(df: pd.DataFrame, ctx: FeatureContext | None = None) -> pd.DataFrame:
    ctx = ctx or FeatureContext()
    out = df.copy()
    for fd in REGISTRY:
        # se escriben de a una para que una feature pueda usar otra anterior
        out[fd.name] = fd.fn(out, ctx).replace([np.inf, -np.inf], np.nan)
    return out.copy()  # copy() desfragmenta el DataFrame


def feature_descriptions() -> dict[str, str]:
    return {fd.name: fd.description for fd in REGISTRY}
