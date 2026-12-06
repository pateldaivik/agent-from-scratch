import pytest

from agent_from_scratch.db import connect, load_tickets

SEED = "data/tickets.csv"


@pytest.fixture
def conn():
    return connect(":memory:")  # fresh, throwaway DB per test


def test_load_tickets_inserts_all_200(conn):
    assert load_tickets(conn, SEED) == 200
    row = conn.execute("SELECT * FROM tickets WHERE id = 1").fetchone()
    assert row["status"] == "open" and row["priority"] in {"low", "medium", "high"}


def test_seed_has_vpn_tickets(conn):
    load_tickets(conn, SEED)
    n = conn.execute("SELECT COUNT(*) FROM tickets WHERE body LIKE '%vpn%'").fetchone()[0]
    assert n >= 5  # the end-to-end demo depends on these


def test_load_tickets_is_safe_to_run_twice(conn):
    load_tickets(conn, SEED)
    assert load_tickets(conn, SEED) == 0
    assert conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0] == 200
