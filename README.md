# agent-from-scratch

A support-ticket agent built without a framework: an LLM calls tools
(`search_tickets`, `get_ticket`, `create_ticket`, `kb_lookup`) in a loop until it can answer.

```
uv sync
cp .env.example .env   # add OPENAI_API_KEY
uv run pytest
```

## Data

`data/tickets.csv` holds 200 tickets from the ticket-triage dataset: 190 random ones plus 10
that mention VPN, added on purpose so the "find tickets about VPN" demo has hits
(a random 200 contained none). Built by `scripts/make_seed.py`.

```
uv run python -m agent_from_scratch.db          # build data/tickets.db
uv run agent-from-scratch "find tickets about VPN"
```
