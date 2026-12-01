"""Load StatsBomb open data for the 2022 FIFA World Cup into pandas.

Data: https://github.com/statsbomb/open-data (free, public; see their licence
and attribution requirements before publishing results).

The first run downloads ~64 event files (a few hundred MB) into ./data_cache.
Later runs read from the cache.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import pandas as pd
import requests

BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
COMPETITION_ID = 43  # FIFA World Cup
SEASON_ID = 106  # 2022
CACHE = Path(__file__).parent / "data_cache"


def _fetch_json(path: str) -> object:
    local = CACHE / path
    if local.exists():
        return json.loads(local.read_text())
    resp = requests.get(f"{BASE}/{path}", timeout=60)
    resp.raise_for_status()
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_text(resp.text)
    return resp.json()


@lru_cache(maxsize=1)
def load_matches() -> pd.DataFrame:
    rows = []
    for m in _fetch_json(f"matches/{COMPETITION_ID}/{SEASON_ID}.json"):
        rows.append(
            {
                "match_id": m["match_id"],
                "date": m["match_date"],
                "stage": m["competition_stage"]["name"],
                "home_team": m["home_team"]["home_team_name"],
                "away_team": m["away_team"]["away_team_name"],
                "home_score": m["home_score"],
                "away_score": m["away_score"],
                "referee": (m.get("referee") or {}).get("name"),
                "stadium": (m.get("stadium") or {}).get("name"),
            }
        )
    return pd.DataFrame(rows).sort_values(["date", "match_id"]).reset_index(drop=True)


def _outcome(e: dict) -> str | None:
    """A single readable outcome per event, where StatsBomb records one."""
    t = e["type"]["name"]
    if t == "Shot":
        return e["shot"]["outcome"]["name"]
    if t == "Pass":
        # StatsBomb omits the outcome for completed passes.
        return (e["pass"].get("outcome") or {}).get("name", "Complete")
    for key in ("dribble", "duel", "interception", "goalkeeper", "ball_receipt"):
        if key in e and isinstance(e[key], dict) and "outcome" in e[key]:
            return e[key]["outcome"]["name"]
    return None


def _card(e: dict) -> str | None:
    for key in ("foul_committed", "bad_behaviour"):
        card = (e.get(key) or {}).get("card")
        if card:
            return card["name"]
    return None


def _flatten(match_id: int, events: list[dict]) -> pd.DataFrame:
    rows = []
    for e in events:
        rows.append(
            {
                "match_id": match_id,
                "period": e["period"],  # 1-2 normal time, 3-4 extra time, 5 shootout
                "minute": e["minute"],
                "second": e["second"],
                "team": e["team"]["name"],
                "player": (e.get("player") or {}).get("name"),
                "type": e["type"]["name"],
                "outcome": _outcome(e),
                "card": _card(e),
                "play_pattern": e["play_pattern"]["name"],
                "xg": (e.get("shot") or {}).get("statsbomb_xg"),
                "under_pressure": bool(e.get("under_pressure", False)),
            }
        )
    return pd.DataFrame(rows)


@lru_cache(maxsize=1)
def load_events() -> pd.DataFrame:
    """All events for all 64 matches, one row per event."""
    match_ids = load_matches()["match_id"].tolist()

    def one(mid: int) -> pd.DataFrame:
        return _flatten(mid, _fetch_json(f"events/{mid}.json"))

    with ThreadPoolExecutor(max_workers=8) as pool:
        frames = list(pool.map(one, match_ids))
    return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    m = load_matches()
    print(f"{len(m)} matches")
    ev = load_events()
    print(f"{len(ev):,} events, {ev['type'].nunique()} event types")
