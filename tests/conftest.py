import pytest

from agent_from_scratch.db import connect, load_tickets


@pytest.fixture
def seeded():
    """In-memory DB with the 200 seed tickets."""
    conn = connect(":memory:")
    load_tickets(conn, "data/tickets.csv")
    return conn
