"""Work out the correct answers for eval/questions.csv yourself, here.

Write your own pandas for each question, then copy the answer into the
expected_answer column. Use the raw data below, NOT tools.py: if you label
with the same code the agent uses, a bug in that code makes both the agent
and your answer key wrong in the same way, and the eval can't catch it.

Check anything surprising against a match report (e.g. FIFA or BBC) too.

Run:  python eval/ground_truth.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data import load_events, load_matches  # noqa: E402

matches = load_matches()
events = load_events()

# Normal time + extra time only. Period 5 is the penalty shootout.
in_play = events[events["period"] <= 4]


def match_id(team_a: str, team_b: str) -> int:
    m = matches[
        ((matches.home_team == team_a) & (matches.away_team == team_b))
        | ((matches.home_team == team_b) & (matches.away_team == team_a))
    ]
    assert len(m) == 1, f"expected one match, found {len(m)}"
    return int(m.match_id.iloc[0])


# --- Worked example (not one of the 30): shots by each team in the opening match.
mid = match_id("Qatar", "Ecuador")
print("Example — shots in Qatar vs Ecuador:")
print(in_play[(in_play.match_id == mid) & (in_play.type == "Shot")].groupby("team").size().to_string())

# --- Your answers. One block per question, e.g.:
# Q11: How many shots did Morocco take against Spain?
# mid = match_id("Morocco", "Spain")
# print("Q11", len(in_play[(in_play.match_id == mid) & (in_play.team == "Morocco") & (in_play.type == "Shot")]))
