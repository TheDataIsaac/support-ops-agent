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
    # Empty means SQLite at db_path. A postgresql:// URL switches to Postgres (see pg_store.py).
    database_url: str = ""
    # "hash" is an offline stand-in that needs no API key. Set an OpenAI embedding model such
    # as text-embedding-3-small for real semantic search over the policy handbook in Postgres.
    embedding_model: str = "hash"
    trace_folder: Path = Path("traces")
    # An order's refunds run at once while they add up to less than this; after that they wait.
    auto_refund_limit: float = 50.0
    auto_credit_limit: float = 25.0  # store credit up to this runs at once; more waits
    return_window_days: int = 30

    # The remote MCP server (mcp_http.py). It stays off until a secret is set.
    mcp_jwt_secret: str = ""
    mcp_issuer: str = "https://auth.example.com"  # the OAuth server that signs access tokens
    mcp_resource_url: str = "http://127.0.0.1:8000/mcp"  # tokens must name this as audience

    # The Slack approval buttons (slack.py). They stay off until a secret is set.
    slack_signing_secret: str = ""

    # The staff REST routes: approvals, orders and the audit log (api.py). They stay off until a
    # key is set, and then every request must send it in the X-API-Key header.
    staff_api_key: str = ""

    # The help desk ticket webhook (api.py). It stays off until a secret is set, and then every
    # delivery must carry a valid HMAC-SHA256 signature in X-Ticket-Signature.
    ticket_webhook_secret: str = ""
