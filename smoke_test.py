"""Check the three tools work, without calling the Claude API.

Run:  python smoke_test.py
"""
import json

from tools import run_tool

CALLS = [
    ("find_matches", {"stage": "Final"}),
    ("find_matches", {"team": "Morocco"}),
    ("get_events", {"team": "Argentina", "event_type": "Shot", "outcome": "Goal", "limit": 5}),
    ("compute", {"operation": "count", "event_type": "Foul Committed", "group_by": "team", "top_n": 3}),
    ("compute", {"operation": "sum", "field": "xg", "event_type": "Shot", "group_by": "team", "top_n": 3}),
    ("compute", {"operation": "count", "event_type": "Not A Real Type"}),  # should return 0, not crash
    ("compute", {"operation": "median"}),  # should return an error message
]

for name, args in CALLS:
    out = run_tool(name, args)
    text = json.dumps(out, default=str)
    print(f"{name}({args})\n  -> {text[:300]}{'...' if len(text) > 300 else ''}\n")
