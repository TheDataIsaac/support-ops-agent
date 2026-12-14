"""Postgres as a second home for the same data, chosen with DATABASE_URL=postgresql://...

The query functions in store.py run here unchanged, through PgConnection below. Three things
differ from SQLite:

1. Locking. SQLite's BEGIN IMMEDIATE locks the whole database for each write. Postgres locks
   single rows with SELECT ... FOR UPDATE (store.lock_order and store.lock_action), so writes
   to different orders don't wait for each other.
2. Types. Money is NUMERIC(10, 2), exact to the cent, and audit log ids come from an identity
   column.
3. pgvector. Each policy handbook section is stored with an embedding, and search_policy
   returns the sections nearest to the question.
"""

from contextlib import contextmanager

import psycopg
from psycopg.rows import dict_row

from support_ops import embeddings, policies
from support_ops.config import Settings

SCHEMA = f"""
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('standard', 'vip'))
);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (id),
    status TEXT NOT NULL CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled')),
    items TEXT NOT NULL,
    total_amount NUMERIC(10, 2) NOT NULL,
    refunded_amount NUMERIC(10, 2) NOT NULL DEFAULT 0,
    store_credit_issued NUMERIC(10, 2) NOT NULL DEFAULT 0,
    final_sale INTEGER NOT NULL DEFAULT 0,
    shipping_address TEXT NOT NULL,
    tracking_number TEXT,
    delivered_at TEXT,
    created_at TEXT NOT NULL,
    CHECK (refunded_amount <= total_amount)
);
CREATE TABLE IF NOT EXISTS webhook_events (
    event_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    status TEXT NOT NULL,
    result_json TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS actions (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,
    ticket_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    args_json TEXT NOT NULL,
    status TEXT NOT NULL,
    policy_rule TEXT NOT NULL,
    reason TEXT NOT NULL,
    decided_by TEXT,
    decision_note TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS policy_sections (
    title TEXT PRIMARY KEY,
    body TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding vector({embeddings.DIMENSIONS}) NOT NULL
);
"""

TABLES = "policy_sections, audit_log, actions, webhook_events, orders, customers"


class PgConnection:
    """A psycopg connection that accepts the SQL written for sqlite3 in store.py.

    sqlite3 marks query parameters with ?, psycopg with %s. execute swaps one for the other, so
    the same query text runs on both. (No query here contains a ? or % of its own.)
    """

    def __init__(self, raw: psycopg.Connection) -> None:
        self.raw = raw

    def execute(self, sql: str, params=()):
        return self.raw.execute(sql.replace("?", "%s"), params)

    def executemany(self, sql: str, rows) -> None:
        with self.raw.cursor() as cursor:
            cursor.executemany(sql.replace("?", "%s"), rows)


class PgStore:
    """The same two methods as store.Store: transaction() for writes and reading() for reads."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.create_tables()

    def create_tables(self) -> None:
        with self.transaction() as conn:
            conn.raw.execute(SCHEMA)

    def reset(self) -> None:
        with self.transaction() as conn:
            conn.raw.execute(f"DROP TABLE IF EXISTS {TABLES}")
        self.create_tables()

    @contextmanager
    def transaction(self):
        """psycopg starts a transaction at the first query. Leaving the `with` block commits it,
        or rolls it back if there was an error, then closes the connection."""
        with psycopg.connect(self.url, row_factory=dict_row) as raw:
            yield PgConnection(raw)

    @contextmanager
    def reading(self):
        """A connection for reads only. Autocommit, so it never sits inside an open
        transaction."""
        with psycopg.connect(self.url, row_factory=dict_row, autocommit=True) as raw:
            yield PgConnection(raw)


def as_vector(numbers: list[float]) -> str:
    """pgvector reads a vector written as text, like '[0.1,0.2,0.3]'."""
    return "[" + ",".join(f"{number:.6f}" for number in numbers) + "]"


def index_policy(conn: PgConnection, settings: Settings) -> None:
    """Store every handbook section with its embedding. `support seed` runs this."""
    sections = policies.handbook(settings)
    texts = [f"{title}. {text}" for title, text in sections.items()]
    vectors = embeddings.embed(texts, settings)
    conn.execute("DELETE FROM policy_sections")
    for (title, text), vector in zip(sections.items(), vectors):
        conn.execute(
            "INSERT INTO policy_sections (title, body, embedding_model, embedding)"
            " VALUES (?, ?, ?, CAST(? AS vector))",
            (title, text, settings.embedding_model, as_vector(vector)),
        )


def search_policy(db: PgStore, settings: Settings, query: str, limit: int = 3) -> list[dict]:
    """The handbook sections nearest to the query. <=> is pgvector's cosine distance: 0 means
    the two vectors point the same way."""
    [vector] = embeddings.embed([query], settings)
    with db.reading() as conn:
        rows = conn.execute(
            "SELECT title, body FROM policy_sections WHERE embedding_model = ?"
            " ORDER BY embedding <=> CAST(? AS vector) LIMIT ?",
            (settings.embedding_model, as_vector(vector), limit),
        ).fetchall()
    if not rows:
        # Vectors from two different models can't be compared, so only rows made with the
        # current model count.
        raise LookupError(
            f"The policy isn't indexed with {settings.embedding_model}. Run `support seed`."
        )
    return [{"section": row["title"], "text": row["body"]} for row in rows]
