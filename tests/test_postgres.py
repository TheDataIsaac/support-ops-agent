"""Tests for the Postgres backend and the pgvector policy search.

The first few run anywhere. The rest need a real Postgres with pgvector and are skipped unless
TEST_DATABASE_URL is set, for example after `docker compose up -d`:

    TEST_DATABASE_URL=postgresql://support:support@localhost:5432/support uv run pytest

They drop and recreate the tables, so point them at a database you don't need.
"""

import os
import threading
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from support_ops import store
from support_ops.api import create_app
from support_ops.config import Settings
from support_ops.embeddings import DIMENSIONS, hash_embedding
from support_ops.guardrails import AlreadyDecided, decide_approval, request_action
from support_ops.mcp_http import make_token
from support_ops.pg_store import PgStore, as_vector, index_policy, search_policy
from support_ops.schema import ActionType
from support_ops.tools import search_policy as tool_search_policy

PG_URL = os.environ.get("TEST_DATABASE_URL", "")
needs_postgres = pytest.mark.skipif(not PG_URL, reason="set TEST_DATABASE_URL to run")
MAYA = "maya.patel@example.com"


# These run without Postgres.


def test_hash_embedding_is_stable_and_has_length_one():
    first = hash_embedding("Refunds of $50 or more wait for a manager")
    again = hash_embedding("Refunds of $50 or more wait for a manager")

    assert first == again
    assert len(first) == DIMENSIONS
    assert sum(value * value for value in first) == pytest.approx(1.0)
    assert hash_embedding("a to of") == [0.0] * DIMENSIONS  # only short words: nothing to count


def test_as_vector_writes_pgvector_text():
    assert as_vector([0.5, -0.25, 1.0]) == "[0.500000,-0.250000,1.000000]"


def test_sqlite_is_the_default(tmp_path: Path):
    settings = Settings(db_path=tmp_path / "support.db", _env_file=None)

    assert isinstance(store.open_store(settings), store.Store)
    with pytest.raises(ValueError):
        store.open_store(settings.model_copy(update={"database_url": "mysql://x"}))


# These need Postgres.


def make_settings() -> Settings:
    return Settings(database_url=PG_URL, _env_file=None)


@pytest.fixture
def pg() -> PgStore:
    db = PgStore(PG_URL)
    db.reset()
    with db.transaction() as conn:
        store.seed_demo_data(conn)
        index_policy(conn, make_settings())
    return db


def refund(db: PgStore, ticket_id: str, order_id: str, amount: float) -> dict:
    settings = make_settings()
    return request_action(
        db, settings, ticket_id, MAYA, ActionType.ISSUE_REFUND, order_id, {"amount": amount}
    )


def refunded(db: PgStore, order_id: str) -> float:
    with db.reading() as conn:
        return store.get_order(conn, order_id).refunded_amount


def run_at_once(count: int, work) -> list:
    """Start `count` threads that call work() at the same moment. Returns each result, or the
    exception it raised."""
    start = threading.Barrier(count)
    results = [None] * count

    def worker(index: int) -> None:
        start.wait()
        try:
            results[index] = work()
        except Exception as error:  # noqa: BLE001 (the test inspects it)
            results[index] = error

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(count)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return results


@needs_postgres
def test_open_store_picks_postgres_from_database_url(pg):
    assert isinstance(store.open_store(make_settings()), PgStore)


@needs_postgres
def test_guardrails_and_idempotency_work_the_same_on_postgres(pg):
    settings = make_settings()

    small = refund(pg, "T-1", "CC-1001", 34.0)
    repeat = refund(pg, "T-1", "CC-1001", 34.0)
    large = refund(pg, "T-1", "CC-1002", 148.0)

    assert small["status"] == "executed"
    assert repeat["action_id"] == small["action_id"]
    assert large["status"] == "pending_approval"
    assert refunded(pg, "CC-1001") == 34.0

    approved = decide_approval(pg, settings, large["approval_id"], True, "kim", "ok")
    assert approved.status == "approved_and_executed"
    assert refunded(pg, "CC-1002") == 148.0
    with pytest.raises(AlreadyDecided):
        decide_approval(pg, settings, large["approval_id"], True, "kim", "again")


@needs_postgres
def test_database_constraints_hold(pg):
    with pytest.raises(psycopg.errors.CheckViolation), pg.transaction() as conn:
        conn.execute("UPDATE orders SET refunded_amount = 500 WHERE id = 'CC-1001'")

    args = ("T-9:issue_refund:CC-1001", "T-9", "CC-1001", "issue_refund", {"amount": 5.0})
    with pg.transaction() as conn:
        store.add_action(conn, *args, "executed", "refund.auto", "test")
    with pytest.raises(psycopg.errors.UniqueViolation), pg.transaction() as conn:
        store.add_action(conn, *args, "executed", "refund.auto", "test")


@needs_postgres
def test_five_reviewers_at_once_execute_the_refund_once(pg):
    settings = make_settings()
    queued = refund(pg, "T-1", "CC-1002", 148.0)

    results = run_at_once(
        5, lambda: decide_approval(pg, settings, queued["approval_id"], True, "kim", "go")
    )

    executed = [r for r in results if not isinstance(r, Exception)]
    already = [r for r in results if isinstance(r, AlreadyDecided)]
    assert len(executed) == 1 and executed[0].status == "approved_and_executed"
    assert len(already) == 4  # the others waited on FOR UPDATE, then saw it was decided
    assert refunded(pg, "CC-1002") == 148.0


@needs_postgres
def test_two_tickets_refunding_one_order_at_once_cant_overspend(pg):
    tickets = iter(["T-A", "T-B"])
    lock = threading.Lock()

    def refund_30():
        with lock:
            ticket = next(tickets)
        return refund(pg, ticket, "CC-1001", 30.0)

    results = run_at_once(2, refund_30)

    # CC-1001 is $34. The second request waited for the first, then saw only $4 left.
    assert sorted(r["status"] for r in results) == ["denied", "executed"]
    assert refunded(pg, "CC-1001") == 30.0


@needs_postgres
def test_one_webhook_event_is_claimed_once_under_load(pg):
    def claim():
        with pg.transaction() as conn:
            return store.claim_event(conn, "evt-race", "T-1")

    results = run_at_once(5, claim)

    assert sorted(state for state, _ in results) == ["new"] + ["processing"] * 4


@needs_postgres
def test_pgvector_finds_the_right_policy_section(pg):
    settings = make_settings()

    def top(query: str) -> str:
        return search_policy(pg, settings, query)[0]["section"]

    assert top("can I get a refund after the return window") == "Returns and refunds"
    assert top("change the shipping address on my order") == "Shipping address changes"
    assert top("store credit for a late delivery") == "Store credit"
    assert top("chargeback dispute with my bank, my lawyer says") == "Escalation"
    # The agent's search_policy tool uses pgvector when the store is Postgres.
    assert tool_search_policy(pg, settings, "shipping address")[0]["section"] == (
        "Shipping address changes"
    )


@needs_postgres
def test_search_refuses_vectors_from_another_model(pg, monkeypatch):
    # The index was built with "hash". Pretend the settings now name an OpenAI model, with a
    # fake embed() so no API call is made.
    other_model = make_settings().model_copy(update={"embedding_model": "text-embedding-3-small"})
    monkeypatch.setattr(
        "support_ops.embeddings.embed", lambda texts, settings: [hash_embedding(t) for t in texts]
    )

    with pytest.raises(LookupError):
        search_policy(pg, other_model, "refund")


@needs_postgres
def test_mcp_server_reads_from_postgres(pg):
    settings = make_settings().model_copy(update={"mcp_jwt_secret": "test-only-" + "x" * 32})
    client = TestClient(create_app(settings))
    token = make_token(settings, "test", ["orders:read"])
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {"name": "get_order_details", "arguments": {"order_id": "CC-1008"}},
    }

    response = client.post("/mcp", json=message, headers={"Authorization": f"Bearer {token}"})

    assert response.status_code == 200
    assert '"total_amount": 310.0' in response.json()["result"]["content"][0]["text"]
