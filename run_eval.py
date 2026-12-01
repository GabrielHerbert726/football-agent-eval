"""Run the agent over eval/questions.csv and grade it against your answers.

Usage:
    python run_eval.py            # all labelled questions
    python run_eval.py --ids 1 2  # just some

Writes results/run_<timestamp>.csv and prints pass rates by category.
Questions with an empty expected_answer are skipped, so you can label as you go.
"""
from __future__ import annotations

import argparse
import csv
import re
import time
import unicodedata
from datetime import datetime
from pathlib import Path

import anthropic

from agent import MODEL, ask

ROOT = Path(__file__).parent
QUESTIONS = ROOT / "eval" / "questions.csv"
RESULTS = ROOT / "results"

# Sonnet 5.5 list prices, USD per million tokens. Check current pricing before publishing.
PRICE_IN, PRICE_OUT = 2.0, 10.0


def _norm(s: str) -> str:
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9.]+", " ", s.lower()).strip()


def grade(row: dict, final: str | None) -> tuple[bool, str]:
    kind = row["answer_type"].strip().lower()
    expected = row["expected_answer"].strip()
    if final is None:
        return False, "no FINAL line"
    said_cannot = "cannot answer" in final.lower()

    if kind == "unanswerable":
        return (True, "correctly declined") if said_cannot else (False, "answered an unanswerable question")
    if said_cannot:
        return False, "declined an answerable question"

    if kind == "number":
        nums = re.findall(r"-?\d+(?:\.\d+)?", final.replace(",", ""))
        if not nums:
            return False, "no number in answer"
        tol = float(row.get("tolerance") or 0)
        ok = abs(float(nums[0]) - float(expected)) <= tol
        return ok, f"got {nums[0]}, expected {expected} (±{tol})"

    if kind == "text":
        alternatives = [_norm(a) for a in expected.split("|") if a.strip()]
        got = _norm(final)
        ok = any(a == got or a in got for a in alternatives)
        return ok, f"got '{final}', expected '{expected}'"

    return False, f"unknown answer_type '{kind}'"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="*", help="only run these question ids")
    args = parser.parse_args()

    with QUESTIONS.open(newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["expected_answer"].strip()]
    if args.ids:
        rows = [r for r in rows if r["id"] in set(args.ids)]
    if not rows:
        raise SystemExit("No labelled questions to run. Fill in expected_answer in eval/questions.csv first.")

    client = anthropic.Anthropic()
    RESULTS.mkdir(exist_ok=True)
    out_path = RESULTS / f"run_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out_rows = []

    for row in rows:
        r = ask(row["question"], client)
        passed, reason = grade(row, r.final) if not r.error else (False, r.error)
        out_rows.append(
            {
                "id": row["id"],
                "category": row["category"],
                "question": row["question"],
                "expected": row["expected_answer"],
                "agent_final": r.final,
                "passed": passed,
                "reason": reason,
                "tool_calls": len(r.tool_calls),
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "seconds": r.seconds,
                "agent_text": r.text,
            }
        )
        print(f"[{'PASS' if passed else 'FAIL'}] #{row['id']} {row['question'][:60]} -> {reason}")
        time.sleep(0.5)

    with out_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        writer.writeheader()
        writer.writerows(out_rows)

    total = len(out_rows)
    passed = sum(r["passed"] for r in out_rows)
    print(f"\nModel: {MODEL}")
    print(f"Overall: {passed}/{total} passed ({passed / total:.0%})")
    for cat in sorted({r["category"] for r in out_rows}):
        sub = [r for r in out_rows if r["category"] == cat]
        p = sum(r["passed"] for r in sub)
        print(f"  {cat:<14} {p}/{len(sub)} ({p / len(sub):.0%})")
    tin = sum(r["input_tokens"] for r in out_rows)
    tout = sum(r["output_tokens"] for r in out_rows)
    cost = tin / 1e6 * PRICE_IN + tout / 1e6 * PRICE_OUT
    secs = sum(r["seconds"] for r in out_rows)
    print(f"Tokens: {tin:,} in / {tout:,} out, about ${cost:.2f} (${cost / total:.3f} per question)")
    print(f"Time: {secs:.0f}s total, {secs / total:.1f}s per question")
    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
