"""Settings, read from environment variables or the .env file."""

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    openai_api_key: str = ""  # only the agent needs it; approvals and the audit log work without
    llm_model: str = "gpt-5.6-luna"
    reasoning_effort: str = "low"
    max_steps: int = 12  # model calls allowed for one ticket
    db_path: Path = Path("data/support.db")
    trace_folder: Path = Path("traces")
    auto_refund_limit: float = 50.0  # refunds below this run at once; this much or more waits
    auto_credit_limit: float = 25.0  # store credit up to this runs at once; more waits
    return_window_days: int = 30
