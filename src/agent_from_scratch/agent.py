"""The agent loop: call the model, run the tools it asks for, append the results, repeat."""

import json
import sqlite3
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from agent_from_scratch.config import Settings
from agent_from_scratch.registry import run_tool, tool_schemas

INSTRUCTIONS = """You are a support assistant for a ticket system.
Use the tools to look things up; never invent ticket ids or details.
When you have the answer, reply briefly and cite ticket ids like #42."""


def is_error(result: str) -> bool:
    """A tool result counts as a failure if it is a JSON object with an "error" key."""
    data = json.loads(result)
    return isinstance(data, dict) and "error" in data and "not found" not in str(data["error"])


TRACE_OUTPUT_CHARS = 200  # enough to debug a tool result without bloating the trace


def make_tracer(path: str, run_id: str) -> Callable[..., None]:
    """Return trace(event, **fields): appends one JSON line per event to the trace file."""

    def trace(event: str, **fields) -> None:
        if not path:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        line = {"ts": round(time.time(), 3), "run": run_id, "event": event, **fields}
        with open(path, "a") as f:  # append: every run adds lines, grouped by run id
            f.write(json.dumps(line, default=str) + "\n")

    return trace


def run_agent(
    question: str,
    conn: sqlite3.Connection,
    client,  # an OpenAI client (or a fake one in tests)
    settings: Settings,
    log: Callable[[str], None] = lambda _msg: None,
) -> str:
    items: list = [{"role": "user", "content": question}]  # the whole conversation so far
    fails = 0  # tool errors in a row; any success resets it
    trace = make_tracer(settings.trace_path, uuid.uuid4().hex[:8])
    trace("start", question=question, model=settings.model)
    for step in range(1, settings.max_steps + 1):
        resp = client.responses.create(
            model=settings.model, instructions=INSTRUCTIONS, input=items, tools=tool_schemas()
        )
        calls = [o for o in resp.output if o.type == "function_call"]
        if not calls:  # no tool requests: the model is done, its text is the answer
            trace("final", step=step, answer=resp.output_text)
            return resp.output_text
        items += resp.output  # keep the model's turn, including its tool calls, in the history
        for c in calls:
            log(f"step {step}: {c.name}({c.arguments})")
            t0 = time.perf_counter()
            result = run_tool(conn, c.name, c.arguments, settings.tool_timeout_s)
            ms = round((time.perf_counter() - t0) * 1000, 1)
            ok = not is_error(result)
            trace("tool", step=step, name=c.name, args=c.arguments, ok=ok, ms=ms,
                  output=result[:TRACE_OUTPUT_CHARS])  # fmt: skip
            items.append({"type": "function_call_output", "call_id": c.call_id, "output": result})
            fails = 0 if ok else fails + 1
        if fails >= settings.max_failures:  # circuit breaker: stop burning steps on a broken tool
            trace("stop", step=step, reason="max_failures")
            return f"Stopped after {fails} tool failures in a row. Last error: {result}"
    trace("stop", step=settings.max_steps, reason="max_steps")
    return f"Stopped after {settings.max_steps} steps without a final answer."
