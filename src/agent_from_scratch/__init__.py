"""A support-ticket agent: an LLM that calls tools in a loop until it can answer.

uv run agent-from-scratch "find tickets about VPN"
"""

import sys


def main() -> None:
    from openai import OpenAI

    from agent_from_scratch.agent import run_agent
    from agent_from_scratch.config import Settings
    from agent_from_scratch.db import connect, load_tickets

    question = " ".join(sys.argv[1:]) or "find tickets about VPN"
    settings = Settings()
    conn = connect(settings.db_path)
    load_tickets(conn, "data/tickets.csv")  # no-op once loaded
    client = OpenAI(api_key=settings.openai_api_key)
    print(f"> {question}")
    print("\n" + run_agent(question, conn, client, settings, log=print))
