import json

from agent_from_scratch.registry import TOOLS, run_tool, tool_schemas


def test_schemas_cover_every_tool_with_description():
    schemas = {s["name"]: s for s in tool_schemas()}
    assert set(schemas) == set(TOOLS)
    assert all(s["type"] == "function" and s["description"] for s in schemas.values())


def test_schema_exposes_limits_and_enums_to_the_model():
    schemas = {s["name"]: s["parameters"] for s in tool_schemas()}
    limit = schemas["search_tickets"]["properties"]["limit"]
    assert limit["maximum"] == 20 and limit["default"] == 5
    assert len(schemas["create_ticket"]["properties"]["queue"]["enum"]) == 8
    assert schemas["get_ticket"]["required"] == ["ticket_id"]


def test_run_tool_happy_path_returns_json_text(seeded):
    out = json.loads(run_tool(seeded, "search_tickets", '{"query": "VPN", "limit": 2}'))
    assert len(out) == 2 and "snippet" in out[0]


def test_run_tool_bad_args_become_an_error_for_the_model(seeded):
    out = json.loads(run_tool(seeded, "search_tickets", '{"query": "VPN", "limit": 500}'))
    assert out["error"][0]["loc"] == ["limit"]


def test_run_tool_invalid_json_and_unknown_tool(seeded):
    assert "error" in json.loads(run_tool(seeded, "search_tickets", "{not json"))
    assert "unknown tool" in json.loads(run_tool(seeded, "delete_everything", "{}"))["error"]


def test_run_tool_kb_lookup_needs_no_db(seeded):
    out = json.loads(run_tool(seeded, "kb_lookup", '{"topic": "vpn"}'))
    assert out["articles"][0]["id"] == "KB-1"


def test_run_tool_exception_becomes_an_error_for_the_model(seeded, monkeypatch):
    def boom(_conn, _args):
        raise RuntimeError("db is down")

    monkeypatch.setitem(TOOLS, "get_ticket", (TOOLS["get_ticket"][0], boom))
    out = json.loads(run_tool(seeded, "get_ticket", '{"ticket_id": 1}'))
    assert out == {"error": "RuntimeError: db is down"}


def test_run_tool_slow_tool_times_out(seeded, monkeypatch):
    import time

    monkeypatch.setitem(TOOLS, "get_ticket", (TOOLS["get_ticket"][0], lambda c, a: time.sleep(0.5)))
    out = json.loads(run_tool(seeded, "get_ticket", '{"ticket_id": 1}', timeout=0.1))
    assert out == {"error": "get_ticket timed out after 0.1s"}
