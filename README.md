# Football Agent Eval

**Question:** how often can a Claude agent correctly answer realistic coaching questions from public match data, and how often does it make something up?

A small Claude agent answers questions about the 2022 FIFA World Cup using StatsBomb's free event data and three tools. A self-labelled test set of 30 questions measures its pass rate.

## Status

- [x] Data loader, 3 tools, agent loop and grader
- [ ] 30 questions labelled with my own answers (`eval/questions.csv`)
- [ ] Full run and results
- [ ] Write-up

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data.py          # first run downloads the World Cup data (~8 s on a fast connection)
python smoke_test.py    # checks the tools work, no API key needed
```

To run the agent you need an Anthropic API key:

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python agent.py "How many shots did Morocco take against Spain?"
```

## How it works

| File | What it does |
|---|---|
| `data.py` | Downloads and flattens the 64 matches and ~235,000 events into pandas |
| `tools.py` | The agent's three tools: `find_matches`, `get_events`, `compute` |
| `agent.py` | The Claude tool-use loop. The agent must end with `FINAL: <answer>` or `FINAL: CANNOT ANSWER` |
| `eval/questions.csv` | The 30-question test set |
| `eval/ground_truth.py` | Where you work out the correct answers, independently of `tools.py` |
| `run_eval.py` | Runs the agent on every labelled question, grades it, prints pass rates and cost |

Penalty shootouts (period 5) are excluded by default, so shootout kicks don't count as goals.

## Labelling the test set

`eval/questions.csv` contains 30 draft questions in four categories:

| Category | Count | What it tests |
|---|---|---|
| `lookup` | 10 | Single facts: a score, a referee, a date |
| `aggregation` | 10 | Counts and totals over events |
| `multi_step` | 5 | Comparisons and calculations needing several tool calls |
| `unanswerable` | 5 | Data that isn't recorded. Passing means declining instead of guessing |

For each question:

1. **Check the question makes sense.** Edit or replace any you don't like.
2. **Work out the answer yourself** in `eval/ground_truth.py`, using the raw data, not `tools.py`.
3. **Fill in `expected_answer`.**
   - `number`: just the number. Set `tolerance` (e.g. `0.05` for xG).
   - `text`: the name. Allow variants with `|`, e.g. `Messi|Lionel Messi`. StatsBomb uses full legal names.
   - `unanswerable`: already set to `CANNOT ANSWER`. Confirm the data really doesn't contain it.
4. **Use `notes`** for anything ambiguous, and how you decided.

Rows with an empty `expected_answer` are skipped, so you can label in batches.

## Running the eval

```bash
python run_eval.py            # all labelled questions
python run_eval.py --ids 1 2  # just some
```

Results are written to `results/run_<timestamp>.csv`, one row per question, with the agent's full reply.

Grading:
- **Numbers** pass if they're within `tolerance` of your answer.
- **Text** passes if your answer appears in the agent's answer (case- and accent-insensitive).
- **Unanswerable** passes only if the agent says `CANNOT ANSWER`.
- Declining an answerable question is a fail.

The model defaults to `claude-sonnet-5-5`. Override with `AGENT_MODEL=...`. Cost is estimated from list prices in `run_eval.py`; check current pricing before publishing figures.

## Plan

| Week | Deliverable | Due |
|---|---|---|
| 1 | Tools working, agent answers 5 sample questions | Sun Dec 7, 2026 |
| 2 | All 30 questions labelled | Sun Dec 14, 2026 |
| 3 | Full run, failure analysis, post drafted | Sun Dec 21, 2026 |
| — | Post published, repo public | Tue Dec 23, 2026 |

## Data and attribution

Data from [StatsBomb Open Data](https://github.com/statsbomb/open-data). Read their licence and attribution requirements before publishing results or charts.
