import pytest
from pydantic import ValidationError

from agent_from_scratch.tools import (
    SNIPPET,
    CreateTicketArgs,
    GetTicketArgs,
    KbLookupArgs,
    SearchTicketsArgs,
    create_ticket,
    get_ticket,
    kb_lookup,
    search_tickets,
)


def test_search_finds_vpn_tickets_case_insensitive(seeded):
    hits = search_tickets(seeded, SearchTicketsArgs(query="vpn", limit=20))
    assert len(hits) >= 5
    for h in hits:  # the match can sit past the snippet, so check the full row
        sql = "SELECT subject, body FROM tickets WHERE id = ?"
        row = seeded.execute(sql, (h["id"],)).fetchone()
        assert "vpn" in (row["subject"] + row["body"]).lower()
    assert set(hits[0]) == {"id", "subject", "queue", "priority", "status", "snippet"}


def test_search_respects_limit_and_truncates_body(seeded):
    hits = search_tickets(seeded, SearchTicketsArgs(query="the", limit=3))
    assert len(hits) == 3
    assert all(len(h["snippet"]) <= SNIPPET for h in hits)


def test_search_no_match_returns_empty_list(seeded):
    assert search_tickets(seeded, SearchTicketsArgs(query="zzqqxx")) == []


def test_search_treats_quotes_as_text_not_sql(seeded):
    # a classic injection attempt just becomes a search string with no hits
    assert search_tickets(seeded, SearchTicketsArgs(query="x' OR '1'='1")) == []


@pytest.mark.parametrize("bad", [{"query": "a"}, {"query": "vpn", "limit": 0}, {"limit": 5}])
def test_search_args_reject_bad_input(bad):
    with pytest.raises(ValidationError):
        SearchTicketsArgs(**bad)


def test_search_args_reject_limit_above_cap():
    with pytest.raises(ValidationError):
        SearchTicketsArgs(query="vpn", limit=500)


def test_get_ticket_returns_full_row(seeded):
    t = get_ticket(seeded, GetTicketArgs(ticket_id=42))
    assert t["id"] == 42 and "body" in t and len(t["body"]) > 0


def test_get_ticket_missing_returns_error_not_exception(seeded):
    assert get_ticket(seeded, GetTicketArgs(ticket_id=999)) == {"found": False, "ticket_id": 999}


def test_get_ticket_rejects_non_positive_id():
    with pytest.raises(ValidationError):
        GetTicketArgs(ticket_id=0)


VPN_DOWN = {"subject": "VPN down", "body": "Cannot connect since 9am."}


def test_create_ticket_inserts_and_is_gettable(seeded):
    args = CreateTicketArgs(**VPN_DOWN, queue="IT Support")
    out = create_ticket(seeded, args)
    assert out == {"id": 201, "status": "open"}
    t = get_ticket(seeded, GetTicketArgs(ticket_id=201))
    assert t["subject"] == "VPN down" and t["priority"] == "medium"


def test_create_ticket_rejects_made_up_queue():
    with pytest.raises(ValidationError):
        CreateTicketArgs(**VPN_DOWN, queue="VPN Team")


@pytest.mark.parametrize("topic", ["VPN", "vpn keeps dropping", "remote access"])
def test_kb_lookup_finds_vpn_article(topic):
    out = kb_lookup(KbLookupArgs(topic=topic))
    assert [a["id"] for a in out["articles"]] == ["KB-1"]
    assert set(out["articles"][0]) == {"id", "title", "steps"}  # keywords stay internal


def test_kb_lookup_unknown_topic_says_so():
    out = kb_lookup(KbLookupArgs(topic="quantum printers"))
    assert out["articles"] == [] and "no article" in out["note"]


def test_kb_lookup_short_topic_does_not_match_inside_keywords():
    # "lo" sits inside "login" but is not a keyword: no false hit
    assert kb_lookup(KbLookupArgs(topic="lo"))["articles"] == []
