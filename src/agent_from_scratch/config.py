from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    openai_api_key: str
    model: str = "gpt-5.4-nano"
    max_steps: int = 8  # hard stop for the agent loop
    tool_timeout_s: float = 2.0  # per tool call
    max_failures: int = 2  # tool errors in a row before we give up
    db_path: str = "data/tickets.db"
    trace_path: str = "traces/agent.jsonl"  # one JSON line per event; "" turns it off
