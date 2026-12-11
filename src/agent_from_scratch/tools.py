"""The agent's tools. Each one takes a validated Pydantic args model and returns plain JSON data."""

import sqlite3
from typing import Literal

from pydantic import BaseModel, Field

Queue = Literal[
    "Technical Support",
    "Product Support",
    "Customer Service",
    "IT Support",
    "Billing and Payments",
    "Returns and Exchanges",
    "Service Outages and Maintenance",
    "Sales and Pre-Sales",
]

SNIPPET = 250  # chars of body per search hit: enough to judge relevance, cheap on tokens


class SearchTicketsArgs(BaseModel):
    """Find tickets whose subject or body mentions a keyword."""

    query: str = Field(min_length=2, description="Keyword or phrase, e.g. 'VPN'")
    limit: int = Field(5, ge=1, le=20, description="Max tickets to return")


def search_tickets(conn: sqlite3.Connection, args: SearchTicketsArgs) -> list[dict]:
    like = f"%{args.query}%"  # the value is passed as a ? parameter, never pasted into the SQL
    rows = conn.execute(
        "SELECT id, subject, queue, priority, status, substr(body, 1, ?) AS snippet "
        "FROM tickets WHERE subject LIKE ? OR body LIKE ? ORDER BY id LIMIT ?",
        (SNIPPET, like, like, args.limit),
    ).fetchall()
    return [dict(r) for r in rows]


class GetTicketArgs(BaseModel):
    """Fetch one ticket in full, by id."""

    ticket_id: int = Field(ge=1, description="The ticket's id, e.g. 42")


def get_ticket(conn: sqlite3.Connection, args: GetTicketArgs) -> dict:
    row = conn.execute("SELECT * FROM tickets WHERE id = ?", (args.ticket_id,)).fetchone()
    if row is None:  # an error the model can act on, not an exception
        return {"found": False, "ticket_id": args.ticket_id}
    return dict(row)


class CreateTicketArgs(BaseModel):
    """Open a new ticket."""

    subject: str = Field(min_length=3, max_length=120)
    body: str = Field(min_length=10)
    queue: Queue
    priority: Literal["low", "medium", "high"] = "medium"


def create_ticket(conn: sqlite3.Connection, args: CreateTicketArgs) -> dict:
    with conn:
        cur = conn.execute(
            "INSERT INTO tickets (subject, body, queue, priority) VALUES (?, ?, ?, ?)",
            (args.subject, args.body, args.queue, args.priority),
        )
    return {"id": cur.lastrowid, "status": "open"}


class AskUserArgs(BaseModel):
    """Ask the user one clarifying question. Use it when the request is ambiguous."""

    question: str = Field(min_length=5, description="One short question, e.g. 'Which ticket?'")


def ask_user(args: AskUserArgs) -> dict:
    return {"asked": args.question}  # the loop ends the run and shows this to the user


# Stub knowledge base: same interface a real one would have (later: embeddings search over docs).
KB = [
    {"id": "KB-1", "title": "Fix VPN disconnects", "keywords": ["vpn", "tunnel", "remote access"],
     "steps": "Update the VPN client, switch to TCP mode, re-import the profile."},
    {"id": "KB-2", "title": "Reset your password", "keywords": ["password", "login", "locked"],
     "steps": "Use 'Forgot password' on the sign-in page; links expire after 15 minutes."},
    {"id": "KB-3", "title": "Request a refund", "keywords": ["refund", "charge", "invoice"],
     "steps": "Refunds within 30 days go to the original payment method in 5-7 days."},
    {"id": "KB-4", "title": "Check service status", "keywords": ["outage", "down", "status"],
     "steps": "See status page; incidents post updates every 30 minutes."},
]  # fmt: skip


class KbLookupArgs(BaseModel):
    """Look up help-center articles on a topic."""

    topic: str = Field(min_length=2, description="Short topic, e.g. 'vpn' or 'refund'")


def kb_lookup(args: KbLookupArgs) -> dict:
    topic = args.topic.lower()
    hits = [
        {k: a[k] for k in ("id", "title", "steps")}
        for a in KB
        if any(kw in topic for kw in a["keywords"])
    ]
    if not hits:
        return {"articles": [], "note": f"no article for '{args.topic}'"}
    return {"articles": hits}
