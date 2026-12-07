import json
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from agent_from_scratch.agent import run_agent
from agent_from_scratch.config import Settings
from agent_from_scratch.registry import TOOLS


def call(name, args, call_id="c1"):
    return NS(type="function_call", name=name, arguments=json.dumps(args), call_id=call_id)


def answer(text):
    return NS(output=[NS(type="message")], output_text=text)


class FakeClient:
    """Plays back scripted model responses and records what it was sent."""

    def __init__(self, script):
        self.script, self.sent = list(script), []
        self.responses = self

    def create(self, **kwargs):
        self.sent.append(kwargs)
        return self.script.pop(0)


@pytest.fixture
def settings(tmp_path):
    return Settings(openai_api_key="test", max_steps=3, trace_path=str(tmp_path / "t.jsonl"))


def test_one_tool_call_then_final_answer(seeded, settings):
    search = NS(output=[call("search_tickets", {"query": "VPN"})])
    client = FakeClient([search, answer("Found #42")])
    assert run_agent("find VPN tickets", seeded, client, settings) == "Found #42"
    second = client.sent[1]["input"]  # the 2nd model call sees the tool result
    result = json.loads(second[-1]["output"])
    assert second[-1]["type"] == "function_call_output" and second[-1]["call_id"] == "c1"
    assert len(result) == 5 and "snippet" in result[0]


def test_answer_without_tools_makes_one_call(seeded, settings):
    client = FakeClient([answer("Hi! Ask me about tickets.")])
    assert run_agent("hello", seeded, client, settings) == "Hi! Ask me about tickets."
    assert len(client.sent) == 1


def test_stops_at_max_steps(seeded, settings):
    looping = [NS(output=[call("kb_lookup", {"topic": "vpn"})]) for _ in range(3)]
    client = FakeClient(looping)
    out = run_agent("loop forever", seeded, client, settings)
    assert out.startswith("Stopped after 3 steps") and len(client.sent) == 3


def test_bad_tool_args_go_back_to_model_not_crash(seeded, settings):
    client = FakeClient([NS(output=[call("get_ticket", {"ticket_id": 0})]), answer("Bad id")])
    assert run_agent("ticket 0?", seeded, client, settings) == "Bad id"
    assert "error" in json.loads(client.sent[1]["input"][-1]["output"])


def test_stops_after_two_failures_in_a_row(seeded, settings, monkeypatch):
    def boom(_conn, _args):
        raise RuntimeError("db is down")

    monkeypatch.setitem(TOOLS, "get_ticket", (TOOLS["get_ticket"][0], boom))
    bad = [NS(output=[call("get_ticket", {"ticket_id": 1})]) for _ in range(2)]
    client = FakeClient(bad)
    out = run_agent("ticket 99999?", seeded, client, settings)
    assert out.startswith("Stopped after 2 tool failures") and len(client.sent) == 2


def test_not_found_is_not_a_failure(seeded, settings):
    missing = [NS(output=[call("get_ticket", {"ticket_id": 99999})]) for _ in range(2)]
    client = FakeClient([*missing, answer("No such ticket")])
    assert run_agent("ticket 99999?", seeded, client, settings) == "No such ticket"


def test_a_success_resets_the_failure_count(seeded, settings):
    bad = NS(output=[call("get_ticket", {"ticket_id": 0})])  # fails validation (ge=1)
    good = NS(output=[call("get_ticket", {"ticket_id": 1})])
    client = FakeClient([bad, good, bad, answer("Done")])  # fail, ok, fail: never 2 in a row
    four_steps = settings.model_copy(update={"max_steps": 4})
    assert run_agent("q", seeded, client, four_steps) == "Done"


def test_trace_has_one_line_per_event(seeded, settings):
    search = NS(output=[call("search_tickets", {"query": "VPN"})])
    run_agent("find VPN tickets", seeded, FakeClient([search, answer("Found #42")]), settings)
    lines = [json.loads(x) for x in Path(settings.trace_path).read_text().splitlines()]
    assert [x["event"] for x in lines] == ["start", "tool", "final"]
    assert lines[1]["name"] == "search_tickets" and lines[1]["ok"] and lines[1]["step"] == 1
    assert len({x["run"] for x in lines}) == 1  # all lines share one run id
