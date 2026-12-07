"""SQLite store for tickets. One table; ids are SQLite rowids so create_ticket can add more.

Build the DB: uv run python -m agent_from_scratch.db
"""

import csv
import sqlite3

SCHEMA = """CREATE TABLE IF NOT EXISTS tickets (
    id       INTEGER PRIMARY KEY,
    subject  TEXT NOT NULL,
    body     TEXT NOT NULL,
    queue    TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high')),
    status   TEXT NOT NULL DEFAULT 'open'
)"""


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path, check_same_thread=False)  # tools run in a worker thread
    conn.row_factory = sqlite3.Row  # rows behave like dicts: row["subject"]
    conn.execute(SCHEMA)
    return conn


def load_tickets(conn: sqlite3.Connection, csv_path: str) -> int:
    """Insert every row of the seed CSV. Returns how many rows were inserted."""
    # TODO(you): make this safe to run twice (no duplicate tickets)
    row_count = conn.execute("SELECT COUNT(*) FROM tickets").fetchone()[0]
    if row_count > 0:
        return 0
    with open(csv_path, newline="") as f:
        rows = [
            (r["subject"] or "(no subject)", r["body"], r["queue"], r["priority"])
            for r in csv.DictReader(f)
        ]
    with conn:  # one transaction: all 200 rows or none
        conn.executemany(
            "INSERT INTO tickets (subject, body, queue, priority) VALUES (?, ?, ?, ?)", rows
        )
    return len(rows)


if __name__ == "__main__":
    from agent_from_scratch.config import Settings

    n = load_tickets(connect(Settings().db_path), "data/tickets.csv")
    print(f"inserted {n} tickets")
