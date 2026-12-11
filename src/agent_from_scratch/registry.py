"""One registry: tool name -> (args model, function). Schemas and dispatch both come from it."""

import json
import sqlite3
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from pydantic import BaseModel, ValidationError

from agent_from_scratch import tools as T

# name -> (args model, function taking (conn, args))
TOOLS: dict[str, tuple[type[BaseModel], Callable[[sqlite3.Connection, BaseModel], object]]] = {
    "search_tickets": (T.SearchTicketsArgs, T.search_tickets),
    "get_ticket": (T.GetTicketArgs, T.get_ticket),
    "create_ticket": (T.CreateTicketArgs, T.create_ticket),
    "kb_lookup": (T.KbLookupArgs, lambda _conn, args: T.kb_lookup(args)),
    "ask_user": (T.AskUserArgs, lambda _conn, args: T.ask_user(args)),
}

# Tools run in worker threads so we can stop *waiting* for a slow one (Python can't kill a thread).
_POOL = ThreadPoolExecutor(max_workers=4)


def tool_schemas() -> list[dict]:
    """The 'menu' sent to the model on every call (OpenAI Responses API format)."""
    return [
        {
            "type": "function",
            "name": name,
            "description": model.__doc__.strip(),
            "parameters": model.model_json_schema(),
        }
        for name, (model, _fn) in TOOLS.items()
    ]


def run_tool(conn: sqlite3.Connection, name: str, arguments: str, timeout: float = 5.0) -> str:
    """Validate the model's JSON arguments, run the tool, return JSON text for the model."""
    if name not in TOOLS:
        return json.dumps({"error": f"unknown tool '{name}'. Available: {list(TOOLS)}"})
    model, fn = TOOLS[name]
    try:
        args = model.model_validate_json(arguments)
    except ValidationError as e:  # bad args go back to the model so it can fix its call
        return json.dumps({"error": e.errors(include_url=False, include_context=False)})
    try:
        result = _POOL.submit(fn, conn, args).result(timeout=timeout)
    except TimeoutError:  # the model hears "too slow" and can try something else
        return json.dumps({"error": f"{name} timed out after {timeout}s"})
    except Exception as e:  # a crashing tool becomes a message the model can react to
        return json.dumps({"error": f"{type(e).__name__}: {e}"})
    return json.dumps(result, default=str)
