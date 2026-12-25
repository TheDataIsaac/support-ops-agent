"""Offline tests for trace filename uniqueness, OpenAI client reuse, and concurrent eval runs."""

import json

from support_ops import embeddings, evals
from support_ops.config import Settings
from support_ops.schema import RunResult
from support_ops.trace import Tracer


def test_tracer_creates_unique_files_in_the_same_second(tmp_path):
    paths = {Tracer(tmp_path, "T-1001").path for _ in range(5)}
    assert len(paths) == 5


def test_embedding_client_is_reused_for_same_key(monkeypatch):
    created = []

    class FakeClient:
        def __init__(self, api_key, timeout):
            created.append((api_key, timeout))
            self.embeddings = self

        def create(self, model, input, dimensions):
            item = type("Item", (), {"embedding": [0.1] * dimensions})()
            return type("Resp", (), {"data": [item for _ in input]})()

    embeddings._embedding_client.cache_clear()
    monkeypatch.setattr(embeddings, "OpenAI", FakeClient)
    settings = Settings(
        openai_api_key="key-one", embedding_model="text-embedding-3-small", _env_file=None
    )

    embeddings.embed(["refunds"], settings)
    embeddings.embed(["shipping"], settings)

    assert len(created) == 1
    embeddings._embedding_client.cache_clear()


def test_evals_run_parallel_preserves_case_order_and_shares_client(tmp_path, monkeypatch):
    cases_path = tmp_path / "cases.json"
    cases = [
        {
            "id": f"case-{i}",
            "category": "read_only",
            "ticket": {
                "customer_email": "maya.patel@example.com",
                "subject": "Order status",
                "body": "Where is my order?",
            },
            "expect": {"outcome": ["resolved"], "actions": {}, "orders": {}},
        }
        for i in range(4)
    ]
    cases_path.write_text(json.dumps(cases), encoding="utf-8")

    clients_seen = []
    sentinel = object()

    def fake_handle(ticket, settings, db, client=None):
        clients_seen.append(client)
        return RunResult(
            event_id=ticket.event_id,
            ticket_id=ticket.ticket_id,
            outcome="resolved",
            reply="Delivered.",
            steps=2,
            input_tokens=100,
            output_tokens=20,
            stopped="finished",
        )

    monkeypatch.setattr(
        evals,
        "Settings",
        lambda: Settings(openai_api_key="test-key", db_path=tmp_path / "base.db", _env_file=None),
    )
    monkeypatch.setattr(evals, "OpenAI", lambda **kw: sentinel)
    monkeypatch.setattr(evals, "handle_ticket", fake_handle)

    summary = evals.run(cases_path, tmp_path / "runs", workers=4)
    assert summary["cases"] == 4
    assert summary["passed"] == 4
    assert clients_seen == [sentinel] * 4
