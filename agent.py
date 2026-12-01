"""A small Claude agent that answers questions about the 2022 World Cup
using the three tools in tools.py.

Usage:
    export ANTHROPIC_API_KEY=...
    python agent.py "How many shots did Morocco take against Spain?"
"""
from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass, field

import anthropic

from tools import TOOLS, run_tool

MODEL = os.environ.get("AGENT_MODEL", "claude-sonnet-5-5")
MAX_TURNS = 10

SYSTEM = """You answer questions about the 2022 FIFA World Cup using StatsBomb event data.
You can only know what the tools return. Rules:
- Always use the tools. Never answer from memory.
- Match scores and goal counts exclude penalty shootouts unless the question asks about the shootout.
- If the data cannot answer the question (for example distance covered, attendance, salaries, weather,
  or anything not recorded as an event), say so. Do not estimate or guess.
- Keep your explanation short.
- End your reply with exactly one line in this form:
  FINAL: <answer>
  Use just the number for numeric answers, just the name for names, and
  FINAL: CANNOT ANSWER when the data does not contain the answer."""


@dataclass
class AgentResult:
    question: str
    final: str | None
    text: str
    tool_calls: list[dict] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0
    error: str | None = None


def extract_final(text: str) -> str | None:
    for line in reversed(text.strip().splitlines()):
        if line.strip().upper().startswith("FINAL:"):
            return line.split(":", 1)[1].strip()
    return None


def ask(question: str, client: anthropic.Anthropic | None = None) -> AgentResult:
    client = client or anthropic.Anthropic()
    messages: list[dict] = [{"role": "user", "content": question}]
    result = AgentResult(question=question, final=None, text="")
    start = time.time()
    try:
        for _ in range(MAX_TURNS):
            resp = client.messages.create(
                model=MODEL, max_tokens=2000, system=SYSTEM, tools=TOOLS, messages=messages
            )
            result.input_tokens += resp.usage.input_tokens
            result.output_tokens += resp.usage.output_tokens
            messages.append({"role": "assistant", "content": resp.content})

            if resp.stop_reason != "tool_use":
                result.text = "".join(b.text for b in resp.content if b.type == "text")
                break

            tool_results = []
            for block in resp.content:
                if block.type != "tool_use":
                    continue
                output = run_tool(block.name, dict(block.input))
                result.tool_calls.append({"name": block.name, "input": dict(block.input)})
                tool_results.append(
                    {"type": "tool_result", "tool_use_id": block.id, "content": json.dumps(output, default=str)}
                )
            messages.append({"role": "user", "content": tool_results})
        else:
            result.error = f"stopped after {MAX_TURNS} turns"
    except anthropic.APIError as exc:
        result.error = f"API error: {exc}"
    result.seconds = round(time.time() - start, 2)
    result.final = extract_final(result.text)
    return result


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit('usage: python agent.py "your question"')
    r = ask(" ".join(sys.argv[1:]))
    print(r.text or r.error)
    print(f"\n[{len(r.tool_calls)} tool calls, {r.input_tokens}+{r.output_tokens} tokens, {r.seconds}s]")
