"""Proveedor StatsBomb Open Data (https://github.com/statsbomb/open-data).

Lee los JSON directo de GitHub con httpx en vez de usar `statsbombpy`:
es una dependencia menos, y el parseo queda bajo nuestro control.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pandas as pd

from scouting.config import data_dir
from scouting.data.base import DataProvider
from scouting.data.providers.statsbomb.parser import PROVIDER, parse_match


class StatsBombProvider(DataProvider):
    name = PROVIDER

    def __init__(self, base_url: str, competitions: list[dict[str, Any]], keep_raw: bool = False, **_: Any):
        self.base_url = base_url.rstrip("/")
        self.competitions = competitions
        self.keep_raw = keep_raw
        self._client = httpx.Client(timeout=60, follow_redirects=True)

    # ------------------------------------------------------------------ HTTP
    def _get_json(self, path: str) -> Any:
        raw_file = data_dir() / "raw" / self.name / path
        if raw_file.exists():
            return json.loads(raw_file.read_text(encoding="utf-8"))
        last_exc: Exception | None = None
        for _ in range(4):
            try:
                r = self._client.get(f"{self.base_url}/{path}")
                r.raise_for_status()
                data = r.json()
                break
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                last_exc = exc
        else:
            raise RuntimeError(f"No se pudo descargar {path}") from last_exc
        if self.keep_raw:
            raw_file.parent.mkdir(parents=True, exist_ok=True)
            raw_file.write_text(json.dumps(data), encoding="utf-8")
        return data

    # ------------------------------------------------------------------ interfaz
    def list_matches(self) -> pd.DataFrame:
        rows = []
        for comp in self.competitions:
            for m in self._get_json(f"matches/{comp['competition_id']}/{comp['season_id']}.json"):
                rows.append(
                    {
                        "match_id": str(m["match_id"]),
                        "competition": m["competition"]["competition_name"],
                        "season": m["season"]["season_name"],
                        "match_date": m["match_date"],
                        "home_team": m["home_team"]["home_team_name"],
                        "away_team": m["away_team"]["away_team_name"],
                        "home_team_id": m["home_team"]["home_team_id"],
                        "away_team_id": m["away_team"]["away_team_id"],
                    }
                )
        return pd.DataFrame(rows)

    def fetch_match_stats(self, match: pd.Series) -> pd.DataFrame:
        events = self._get_json(f"events/{match['match_id']}.json")
        lineups = self._get_json(f"lineups/{match['match_id']}.json")
        return parse_match(events, lineups, match.to_dict())
