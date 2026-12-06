from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")
    openai_api_key: str
    model: str = "gpt-5.4-nano"
    max_steps: int = 8  # hard stop for the agent loop
    db_path: str = "data/tickets.db"
