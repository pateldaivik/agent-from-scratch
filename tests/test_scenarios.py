"""Ten end-to-end scenarios: a scripted model drives the real loop, tools and DB."""

import json
import time

from fakes import FakeClient, answer, call, rate_limited, turn

from agent_from_scratch import agent
from agent_from_scratch.agent import MAX_REPEATS, run_agent
from agent_from_scratch.registry import TOOLS


def swap_tool(monkeypatch, name, fn):
    """Replace a tool's function, keep its args model."""
    monkeypatch.setitem(TOOLS, name, (TOOLS[name][0], fn))


def last_outputs(client, n):
    """The last n tool outputs the model was shown on its most recent call."""
    return client.sent[-1]["input"][-n:]


def test_01_happy_path_cites_a_ticket(seeded, settings):
    client = FakeClient([turn(call("search_tickets", {"query": "VPN"})), answer("See #42")])
    assert run_agent("VPN keeps dropping", seeded, client, settings) == "See #42"
    assert len(json.loads(last_outputs(client, 1)[0]["output"])) == 5


def test_02_two_calls_in_one_turn_both_answered(seeded, settings):
    both = turn(
        call("get_ticket", {"ticket_id": 1}, "c1"), call("get_ticket", {"ticket_id": 2}, "c2")
    )
    client = FakeClient([both, answer("Compared #1 and #2")])
    run_agent("compare 1 and 2", seeded, client, settings)
    outs = last_outputs(client, 2)
    assert [o["call_id"] for o in outs] == ["c1", "c2"]
    assert [json.loads(o["output"])["id"] for o in outs] == [1, 2]


def test_03_unknown_tool_goes_back_as_error(seeded, settings):
    client = FakeClient([turn(call("delete_all", {})), answer("I can't do that")])
    assert run_agent("wipe it", seeded, client, settings) == "I can't do that"
    assert "unknown tool" in json.loads(last_outputs(client, 1)[0]["output"])["error"]


def test_04_malformed_json_args_go_back_as_error(seeded, settings):
    client = FakeClient([turn(call("get_ticket", "{ticket_id: 1")), answer("Retrying")])
    assert run_agent("ticket 1", seeded, client, settings) == "Retrying"
    assert "error" in json.loads(last_outputs(client, 1)[0]["output"])


def test_05_tool_that_always_fails_trips_the_breaker(seeded, settings, monkeypatch):
    def down(_conn, _args):
        raise ConnectionError("db is down")

    swap_tool(monkeypatch, "search_tickets", down)
    client = FakeClient([turn(call("search_tickets", {"query": "VPN"}))] * 3)
    out = run_agent("VPN tickets?", seeded, client, settings)
    assert out.startswith("Stopped after 2 tool failures") and "db is down" in out
    assert len(client.sent) == 2  # stopped before the 3rd model call


def test_06_slow_tool_times_out_and_model_hears_it(seeded, settings, monkeypatch):
    swap_tool(monkeypatch, "kb_lookup", lambda _c, _a: time.sleep(0.3))
    fast = settings.model_copy(update={"tool_timeout_s": 0.05})
    client = FakeClient([turn(call("kb_lookup", {"topic": "vpn"})), answer("KB is slow")])
    assert run_agent("vpn help", seeded, client, fast) == "KB is slow"
    assert "timed out" in json.loads(last_outputs(client, 1)[0]["output"])["error"]


def test_07_not_found_is_an_answer_not_a_failure(seeded, settings):
    missing = turn(call("get_ticket", {"ticket_id": 99999}))
    client = FakeClient([missing, missing, answer("No ticket #99999")])
    assert run_agent("ticket 99999?", seeded, client, settings) == "No ticket #99999"


def test_08_ambiguous_request_asks_instead_of_guessing(seeded, settings):
    client = FakeClient([turn(call("ask_user", {"question": "Which ticket is broken?"}))])
    out = run_agent("it's broken, fix it", seeded, client, settings)
    assert out == "Which ticket is broken?" and len(client.sent) == 1  # one call, then hand back
    assert "ask_user" in client.sent[0]["instructions"]  # the prompt says when to ask
    assert seeded.execute("SELECT count(*) FROM tickets").fetchone()[0] == 200  # nothing written


def test_09_same_call_on_repeat_stops_early(seeded, settings):
    roomy = settings.model_copy(update={"max_steps": 8})
    spellings = ['{"topic":"vpn"}', '{"topic": "vpn"}', '{ "topic" : "vpn" }'] * 3
    client = FakeClient([turn(call("kb_lookup", s)) for s in spellings])
    out = run_agent("vpn?", seeded, client, roomy)
    assert out.startswith("Stopped: kb_lookup repeated")
    assert len(client.sent) == MAX_REPEATS + 1  # well before max_steps


def test_10_rate_limit_is_retried_with_backoff(seeded, settings, monkeypatch):
    waits = []
    monkeypatch.setattr(agent.time, "sleep", waits.append)  # record waits, don't really sleep
    client = FakeClient([rate_limited(), rate_limited(), answer("Back online")])
    assert run_agent("hi", seeded, client, settings) == "Back online"
    assert len(client.sent) == 3 and len(waits) == 2 and waits[1] > waits[0]  # waits grow
