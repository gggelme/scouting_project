"""Eventos + lineups de StatsBomb de UN partido -> filas del contrato player_match.

Es la única pieza del proyecto que conoce el formato de eventos de StatsBomb.
Coordenadas StatsBomb: cancha de 120 x 80 yardas, se ataca siempre hacia x=120.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from math import hypot
from typing import Any

import pandas as pd

from scouting.data.schema import STAT_COLUMNS

PROVIDER = "statsbomb"

# Posición StatsBomb -> rol canónico (ver schema.ROLES)
POSITION_TO_ROLE: dict[str, str] = {
    "Goalkeeper": "GK",
    "Right Back": "FB", "Left Back": "FB", "Right Wing Back": "FB", "Left Wing Back": "FB",
    "Right Center Back": "CB", "Center Back": "CB", "Left Center Back": "CB",
    "Right Defensive Midfield": "DM", "Center Defensive Midfield": "DM", "Left Defensive Midfield": "DM",
    "Right Center Midfield": "CM", "Center Midfield": "CM", "Left Center Midfield": "CM",
    "Right Midfield": "W", "Left Midfield": "W", "Right Wing": "W", "Left Wing": "W",
    "Right Attacking Midfield": "AM", "Center Attacking Midfield": "AM", "Left Attacking Midfield": "AM",
    "Right Center Forward": "ST", "Center Forward": "ST", "Left Center Forward": "ST",
    "Secondary Striker": "ST",
}

GOAL_X, GOAL_Y = 120.0, 40.0
FINAL_THIRD_X = 80.0
LONG_PASS_YARDS = 32.0
# Reloj de inicio de cada período en StatsBomb (minutos)
PERIOD_START = {1: 0.0, 2: 45.0, 3: 90.0, 4: 105.0}
SET_PIECE_PASS_TYPES = {"Corner", "Goal Kick", "Kick Off", "Throw-in"}
TACKLE_WON = {"Won", "Success", "Success In Play", "Success Out"}
ON_TARGET = {"Goal", "Saved", "Saved To Post"}


# --------------------------------------------------------------------------- geometría
def _dist_to_goal(loc: list[float]) -> float:
    return hypot(GOAL_X - loc[0], GOAL_Y - loc[1])


def _in_box(loc: list[float]) -> bool:
    return loc[0] >= 102.0 and 18.0 <= loc[1] <= 62.0


def _is_progressive(start: list[float], end: list[float], min_advance: float) -> bool:
    """Acerca la pelota al arco al menos un 25% y avanza `min_advance` yardas en x."""
    return _dist_to_goal(end) <= 0.75 * _dist_to_goal(start) and (end[0] - start[0]) >= min_advance


# --------------------------------------------------------------------------- minutos
class _MatchClock:
    """Convierte (reloj, período) a minutos transcurridos reales, contando descuentos."""

    def __init__(self, events: list[dict[str, Any]]):
        last: dict[int, float] = defaultdict(float)
        for e in events:
            p = e["period"]
            if p in PERIOD_START:
                last[p] = max(last[p], e["minute"] + e["second"] / 60)
        self.length = {p: max(last[p] - PERIOD_START[p], 0.0) for p in last}
        self.total = sum(self.length.values())

    def elapsed(self, event: dict[str, Any]) -> float:
        period = event["period"]
        if period not in PERIOD_START:
            return self.total
        before = sum(v for p, v in self.length.items() if p < period)
        within = event["minute"] + event["second"] / 60 - PERIOD_START[period]
        return before + min(max(within, 0.0), self.length.get(period, 0.0))


def _card(e: dict[str, Any]) -> str | None:
    key = {"Foul Committed": "foul_committed", "Bad Behaviour": "bad_behaviour"}.get(e["type"]["name"])
    return e.get(key, {}).get("card", {}).get("name") if key else None


def _player_minutes_and_roles(
    events: list[dict], lineups: list[dict], clock: _MatchClock, team_names: dict[int, str]
) -> dict[str, dict]:
    """Minutos y rol de cada jugador, a partir de los EVENTOS.

    Nota: en los datos 2015/16 los tramos de posición de los lineups vienen con
    períodos inconsistentes (y no cortan en las expulsiones), por eso no se usan.
    - Entrada: evento Starting XI (minuto 0) o Substitution (el reemplazante).
    - Salida: Substitution (el reemplazado), roja / doble amarilla, o el final.
    - Rol: la posición más frecuente en sus eventos (aproxima el tiempo en cada puesto).
    """
    on: dict[str, float] = {}
    off: dict[str, float] = {}
    team_of: dict[str, str] = {}
    starters: set[str] = set()
    positions: dict[str, Counter] = defaultdict(Counter)

    def team(e: dict) -> str:
        # Los eventos a veces traen nombres distintos para el mismo equipo
        # ("Caen" / "Stade Malherbe Caen"): se usa el id -> nombre del listado de partidos.
        return team_names.get(e["team"].get("id"), e["team"]["name"])

    for e in events:
        t = e["type"]["name"]
        if t == "Starting XI":
            for p in e["tactics"]["lineup"]:
                pid = str(p["player"]["id"])
                on[pid] = 0.0
                starters.add(pid)
                team_of[pid] = team(e)
                # el puesto inicial cuenta como evidencia, por si no tiene eventos
                if role := POSITION_TO_ROLE.get(p["position"]["name"]):
                    positions[pid][role] += 1
            continue
        if "player" not in e:
            continue
        pid = str(e["player"]["id"])
        team_of.setdefault(pid, team(e))
        if role := POSITION_TO_ROLE.get(e.get("position", {}).get("name", "")):
            positions[pid][role] += 1
        if t == "Substitution":
            off[pid] = clock.elapsed(e)
            rep = str(e["substitution"]["replacement"]["id"])
            on.setdefault(rep, clock.elapsed(e))
            team_of.setdefault(rep, team(e))
        elif _card(e) in ("Red Card", "Second Yellow"):
            off[pid] = min(off.get(pid, clock.total), clock.elapsed(e))

    names = {
        str(p["player_id"]): p.get("player_nickname") or p["player_name"]
        for team in lineups
        for p in team["lineup"]
    }

    out: dict[str, dict] = {}
    for pid, start in on.items():
        minutes = max(off.get(pid, clock.total) - start, 0.0)
        if minutes <= 0 or not positions[pid]:
            continue
        out[pid] = {
            "team": team_of[pid],
            "player_name": names.get(pid, pid),
            "role": positions[pid].most_common(1)[0][0],
            "minutes": minutes,
            "started": pid in starters,
        }
    return out


# --------------------------------------------------------------------------- conteo de eventos
def _count_events(events: list[dict[str, Any]]) -> dict[str, Counter]:
    stats: dict[str, Counter] = defaultdict(Counter)
    pass_owner: dict[str, str] = {}  # id de pase -> jugador (para xA)
    shot_xg_by_key_pass: dict[str, float] = {}

    for e in events:
        if "player" not in e:
            continue
        pid = str(e["player"]["id"])
        s = stats[pid]
        t = e["type"]["name"]
        loc = e.get("location")

        if t == "Pass":
            p = e["pass"]
            ptype = p.get("type", {}).get("name")
            if ptype == "Throw-in":
                continue
            done = "outcome" not in p
            end = p.get("end_location")
            pass_owner[e["id"]] = pid
            s["passes"] += 1
            s["passes_completed"] += done
            if p.get("length", 0) >= LONG_PASS_YARDS:
                s["long_passes"] += 1
                s["long_passes_completed"] += done
            if p.get("cross"):
                s["crosses"] += 1
                s["crosses_completed"] += done
            if p.get("through_ball") or p.get("technique", {}).get("name") == "Through Ball":
                s["through_balls"] += 1
            if p.get("shot_assist") or p.get("goal_assist"):
                s["key_passes"] += 1
            if p.get("goal_assist"):
                s["assists"] += 1
            if p.get("aerial_won"):
                s["aerials_won"] += 1
            if done and loc and end:
                if ptype not in SET_PIECE_PASS_TYPES and _is_progressive(loc, end, 10):
                    s["progressive_passes"] += 1
                if end[0] >= FINAL_THIRD_X > loc[0]:
                    s["passes_into_final_third"] += 1
                if _in_box(end) and not _in_box(loc) and ptype != "Corner":
                    s["passes_into_box"] += 1

        elif t == "Shot":
            sh = e["shot"]
            xg = sh.get("statsbomb_xg", 0.0) or 0.0
            penalty = sh.get("type", {}).get("name") == "Penalty"
            outcome = sh.get("outcome", {}).get("name")
            s["shots"] += 1
            s["xg"] += xg
            s["shots_on_target"] += outcome in ON_TARGET
            if outcome == "Goal":
                s["goals"] += 1
                s["np_goals"] += not penalty
            if not penalty:
                s["npxg"] += xg
            if sh.get("aerial_won"):
                s["aerials_won"] += 1
            if sh.get("key_pass_id"):
                shot_xg_by_key_pass[sh["key_pass_id"]] = xg

        elif t == "Dribble":
            s["dribbles"] += 1
            s["dribbles_completed"] += e.get("dribble", {}).get("outcome", {}).get("name") == "Complete"

        elif t == "Carry":
            end = e.get("carry", {}).get("end_location")
            s["carries"] += 1
            if loc and end:
                s["carry_distance"] += hypot(end[0] - loc[0], end[1] - loc[1])
                s["progressive_carries"] += _is_progressive(loc, end, 5)
                s["carries_into_final_third"] += end[0] >= FINAL_THIRD_X > loc[0]
                s["carries_into_box"] += _in_box(end) and not _in_box(loc)

        elif t == "Ball Receipt*":
            if "outcome" not in e.get("ball_receipt", {}):
                s["receptions"] += 1
                s["box_receptions"] += bool(loc) and _in_box(loc)

        elif t == "Dispossessed":
            s["dispossessed"] += 1

        elif t == "Miscontrol":
            s["miscontrols"] += 1
            s["aerials_won"] += bool(e.get("miscontrol", {}).get("aerial_won"))

        elif t == "Duel":
            dtype = e.get("duel", {}).get("type", {}).get("name")
            if dtype == "Tackle":
                s["tackles"] += 1
                s["tackles_won"] += e["duel"].get("outcome", {}).get("name") in TACKLE_WON
            elif dtype == "Aerial Lost":
                s["aerials_lost"] += 1

        elif t == "Interception":
            s["interceptions"] += 1
        elif t == "Block":
            s["blocks"] += 1
        elif t == "Clearance":
            s["clearances"] += 1
            s["aerials_won"] += bool(e.get("clearance", {}).get("aerial_won"))
        elif t == "Pressure":
            s["pressures"] += 1
            s["pressures_high"] += bool(loc) and loc[0] >= FINAL_THIRD_X
        elif t == "Ball Recovery":
            s["ball_recoveries"] += not e.get("ball_recovery", {}).get("recovery_failure", False)
        elif t == "Dribbled Past":
            s["dribbled_past"] += 1
        elif t == "Error":
            s["errors"] += 1
        elif t == "Foul Won":
            s["fouls_won"] += 1
        elif t in ("Foul Committed", "Bad Behaviour"):
            if t == "Foul Committed":
                s["fouls_committed"] += 1
            card = _card(e)
            if card == "Yellow Card":
                s["yellow_cards"] += 1
            elif card in ("Red Card", "Second Yellow"):
                s["red_cards"] += 1
        elif t == "Goal Keeper":
            gk = e.get("goalkeeper", {}).get("type", {}).get("name", "")
            if gk.startswith("Shot Saved") or gk in ("Penalty Saved", "Save"):
                s["gk_saves"] += 1
                s["gk_shots_faced"] += 1
            elif gk in ("Goal Conceded", "Penalty Conceded"):
                s["gk_goals_conceded"] += 1
                s["gk_shots_faced"] += 1

    for pass_id, xg in shot_xg_by_key_pass.items():
        if pass_id in pass_owner:
            stats[pass_owner[pass_id]]["xa"] += xg
    return stats


# --------------------------------------------------------------------------- API
def parse_match(events: list[dict], lineups: list[dict], match: dict[str, Any]) -> pd.DataFrame:
    """Un partido -> DataFrame con el contrato player_match."""
    clock = _MatchClock(events)
    team_names = {
        match[f"{side}_team_id"]: match[f"{side}_team"]
        for side in ("home", "away")
        if f"{side}_team_id" in match
    }
    players = _player_minutes_and_roles(events, lineups, clock, team_names)
    counts = _count_events(events)

    rows = []
    for pid, info in players.items():
        c = counts.get(pid, Counter())
        rows.append(
            {
                "provider": PROVIDER,
                "competition": match["competition"],
                "season": match["season"],
                "match_id": str(match["match_id"]),
                "match_date": match["match_date"],
                "player_id": pid,
                **info,
                **{col: float(c.get(col, 0)) for col in STAT_COLUMNS},
            }
        )
    return pd.DataFrame(rows)
