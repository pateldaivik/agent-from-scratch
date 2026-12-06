"""The agent loop: call the model, run the tools it asks for, append the results, repeat."""

import sqlite3
from collections.abc import Callable

from agent_from_scratch.config import Settings
from agent_from_scratch.registry import run_tool, tool_schemas

INSTRUCTIONS = """You are a support assistant for a ticket system.
Use the tools to look things up; never invent ticket ids or details.
When you have the answer, reply briefly and cite ticket ids like #42."""


def run_agent(
    question: str,
    conn: sqlite3.Connection,
    client,  # an OpenAI client (or a fake one in tests)
    settings: Settings,
    log: Callable[[str], None] = lambda _msg: None,
) -> str:
    items: list = [{"role": "user", "content": question}]  # the whole conversation so far
    for step in range(1, settings.max_steps + 1):
        resp = client.responses.create(
            model=settings.model, instructions=INSTRUCTIONS, input=items, tools=tool_schemas()
        )
        calls = [o for o in resp.output if o.type == "function_call"]
        if not calls:  # no tool requests: the model is done, its text is the answer
            return resp.output_text
        items += resp.output  # keep the model's turn, including its tool calls, in the history
        for c in calls:
            log(f"step {step}: {c.name}({c.arguments})")
            result = run_tool(conn, c.name, c.arguments)
            items.append({"type": "function_call_output", "call_id": c.call_id, "output": result})
    return f"Stopped after {settings.max_steps} steps without a final answer."
