"""The three tools the agent can call, plus their JSON schemas for the Claude API.

Every tool returns plain JSON-serialisable data. Errors are returned as
{"error": "..."} rather than raised, so the agent can read them and recover.
"""
from __future__ import annotations

import unicodedata
from typing import Any

import pandas as pd

from data import load_events, load_matches

MAX_ROWS = 25


def _fold(text: str) -> str:
    """Lower-case and strip accents, so 'Mbappe' matches 'Mbappé'."""
    return "".join(c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)).lower()

# ---------------------------------------------------------------------------
# Shared filtering
# ---------------------------------------------------------------------------

FILTER_PROPS: dict[str, Any] = {
    "match_id": {"type": "integer", "description": "Only events from this match (get it from find_matches)."},
    "team": {"type": "string", "description": "Team name, e.g. 'Argentina'. Case-insensitive exact match."},
    "player": {"type": "string", "description": "Player name or part of it, e.g. 'Messi'. Case- and accent-insensitive substring match. "
        "StatsBomb uses full legal names (e.g. 'Lionel Andrés Messi Cuccittini'), so search by surname."},
    "event_type": {
        "type": "string",
        "description": "StatsBomb event type, e.g. 'Shot', 'Pass', 'Foul Committed', 'Pressure', "
        "'Dribble', 'Interception', 'Clearance', 'Substitution', 'Own Goal Against'.",
    },
    "outcome": {
        "type": "string",
        "description": "Event outcome. Shots: 'Goal', 'Saved', 'Off T', 'Blocked', 'Post', 'Wayward'. "
        "Passes: 'Complete', 'Incomplete', 'Out', 'Offside'. Dribbles: 'Complete', 'Incomplete'.",
    },
    "card": {"type": "string", "description": "'Yellow Card', 'Second Yellow' or 'Red Card'."},
    "periods": {
        "type": "array",
        "items": {"type": "integer"},
        "description": "Periods to include: 1 and 2 are normal time, 3 and 4 extra time, 5 the penalty shootout. "
        "Default is 1-4, which EXCLUDES shootouts. Shootout kicks are not goals in the match score.",
    },
    "minute_from": {"type": "integer", "description": "Include events at or after this match minute."},
    "minute_to": {"type": "integer", "description": "Include events at or before this match minute."},
    "play_pattern": {"type": "string", "description": "e.g. 'From Corner', 'From Free Kick', 'Regular Play', 'From Counter'."},
}


def _filter(
    match_id: int | None = None,
    team: str | None = None,
    player: str | None = None,
    event_type: str | None = None,
    outcome: str | None = None,
    card: str | None = None,
    periods: list[int] | None = None,
    minute_from: int | None = None,
    minute_to: int | None = None,
    play_pattern: str | None = None,
) -> pd.DataFrame:
    ev = load_events()
    mask = ev["period"].isin(periods or [1, 2, 3, 4])
    if match_id is not None:
        mask &= ev["match_id"] == int(match_id)
    if team:
        mask &= ev["team"].str.lower() == team.lower()
    if player:
        mask &= ev["player"].fillna("").map(_fold).str.contains(_fold(player), regex=False)
    if event_type:
        mask &= ev["type"].str.lower() == event_type.lower()
    if outcome:
        mask &= ev["outcome"].fillna("").str.lower() == outcome.lower()
    if card:
        mask &= ev["card"].fillna("").str.lower() == card.lower()
    if minute_from is not None:
        mask &= ev["minute"] >= minute_from
    if minute_to is not None:
        mask &= ev["minute"] <= minute_to
    if play_pattern:
        mask &= ev["play_pattern"].str.lower() == play_pattern.lower()
    return ev[mask]


# ---------------------------------------------------------------------------
# Tool 1: find_matches
# ---------------------------------------------------------------------------

def find_matches(team: str | None = None, opponent: str | None = None, stage: str | None = None) -> dict:
    m = load_matches()
    if team:
        t = team.lower()
        m = m[(m["home_team"].str.lower() == t) | (m["away_team"].str.lower() == t)]
    if opponent:
        o = opponent.lower()
        m = m[(m["home_team"].str.lower() == o) | (m["away_team"].str.lower() == o)]
    if stage:
        m = m[m["stage"].str.lower() == stage.lower()]
    return {"count": len(m), "matches": m.to_dict(orient="records")}


# ---------------------------------------------------------------------------
# Tool 2: get_events
# ---------------------------------------------------------------------------

def get_events(limit: int = 10, **filters: Any) -> dict:
    try:
        df = _filter(**filters)
    except Exception as exc:  # noqa: BLE001 - surface any bad filter to the agent
        return {"error": str(exc)}
    cols = ["match_id", "period", "minute", "second", "team", "player", "type", "outcome", "card", "play_pattern", "xg"]
    rows = df[cols].head(min(int(limit), MAX_ROWS))
    return {
        "total_matching_events": len(df),
        "returned": len(rows),
        "events": rows.astype(object).where(rows.notna(), None).to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# Tool 3: compute
# ---------------------------------------------------------------------------

GROUPABLE = ["team", "player", "match_id", "type", "outcome", "period", "play_pattern", "card"]


def compute(
    operation: str = "count",
    field: str | None = None,
    group_by: str | None = None,
    top_n: int = 10,
    **filters: Any,
) -> dict:
    try:
        df = _filter(**filters)
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}
    if operation not in {"count", "sum", "mean"}:
        return {"error": "operation must be 'count', 'sum' or 'mean'"}
    if operation != "count" and field not in {"xg", "minute"}:
        return {"error": "for sum/mean, field must be 'xg' or 'minute'"}
    if group_by and group_by not in GROUPABLE:
        return {"error": f"group_by must be one of {GROUPABLE}"}

    def agg(frame: pd.DataFrame) -> float:
        if operation == "count":
            return int(len(frame))
        series = frame[field].dropna()
        return round(float(series.sum() if operation == "sum" else series.mean()), 4) if len(series) else 0.0

    if not group_by:
        return {"operation": operation, "field": field, "matching_events": len(df), "value": agg(df)}

    grouped = [{group_by: k, "value": agg(g)} for k, g in df.groupby(group_by, dropna=True)]
    grouped.sort(key=lambda r: r["value"], reverse=True)
    return {
        "operation": operation,
        "field": field,
        "group_by": group_by,
        "groups_total": len(grouped),
        "top": grouped[: max(1, int(top_n))],
    }


# ---------------------------------------------------------------------------
# Schemas for the Claude API
# ---------------------------------------------------------------------------

TOOLS = [
    {
        "name": "find_matches",
        "description": "List 2022 World Cup matches with date, stage, teams, final score (after extra time, excluding "
        "shootouts), referee and stadium. Filter by team, opponent and/or stage "
        "('Group Stage', 'Round of 16', 'Quarter-finals', 'Semi-finals', '3rd Place Final', 'Final').",
        "input_schema": {
            "type": "object",
            "properties": {
                "team": {"type": "string"},
                "opponent": {"type": "string"},
                "stage": {"type": "string"},
            },
        },
    },
    {
        "name": "get_events",
        "description": "Return individual match events that match the filters (up to 25 rows) plus the total "
        "number of matching events. Use it to inspect what happened; use compute for totals.",
        "input_schema": {
            "type": "object",
            "properties": {**FILTER_PROPS, "limit": {"type": "integer", "description": "Rows to return, max 25."}},
        },
    },
    {
        "name": "compute",
        "description": "Count events, or sum/average a numeric field ('xg' or 'minute'), over events matching the "
        "filters. Optionally group by a column and return the top groups, largest first.",
        "input_schema": {
            "type": "object",
            "properties": {
                **FILTER_PROPS,
                "operation": {"type": "string", "enum": ["count", "sum", "mean"]},
                "field": {"type": "string", "enum": ["xg", "minute"]},
                "group_by": {"type": "string", "enum": GROUPABLE},
                "top_n": {"type": "integer"},
            },
            "required": ["operation"],
        },
    },
]

TOOL_FUNCTIONS = {"find_matches": find_matches, "get_events": get_events, "compute": compute}


def run_tool(name: str, args: dict) -> dict:
    fn = TOOL_FUNCTIONS.get(name)
    if fn is None:
        return {"error": f"unknown tool {name}"}
    try:
        return fn(**args)
    except TypeError as exc:
        return {"error": f"bad arguments: {exc}"}
