"""Offline tests for the staff key on the REST routes, and the reviewer name on approvals."""

import asyncio
import hashlib
import hmac
import json
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from support_ops.api import create_app
from support_ops.config import Settings
from support_ops.guardrails import request_action
from support_ops.schema import ActionType
from support_ops.store import Store, get_order, seed_demo_data

STAFF_KEY = "test-only-staff-key"  # fake
WEBHOOK_SECRET = "test-only-webhook-secret"  # fake
STAFF_ROUTES = [
    ("get", "/approvals"),
    ("get", "/orders/CC-1002"),
    ("get", "/audit/T-1"),
    ("post", "/approvals/any-id/approve"),
    ("post", "/approvals/any-id/reject"),
]


def make_client(tmp_path: Path, staff_api_key: str):
    settings = Settings(
        db_path=tmp_path / "support.db", staff_api_key=staff_api_key, _env_file=None
    )
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    # A $148 refund waiting for a person.
    queued = request_action(
        db, settings, "T-1", "maya.patel@example.com", ActionType.ISSUE_REFUND, "CC-1002",
        {"amount": 148.0},
    )  # fmt: skip
    return TestClient(create_app(settings)), db, queued["approval_id"]


@pytest.mark.parametrize(("method", "path"), STAFF_ROUTES)
def test_staff_routes_refuse_a_missing_or_wrong_key(tmp_path, method, path):
    client, _, _ = make_client(tmp_path, STAFF_KEY)
    body = {"json": {"reviewer": "ana"}} if method == "post" else {}

    assert getattr(client, method)(path, **body).status_code == 401
    wrong = {"X-API-Key": "not-the-key"}
    assert getattr(client, method)(path, headers=wrong, **body).status_code == 401


@pytest.mark.parametrize(("method", "path"), STAFF_ROUTES)
def test_staff_routes_are_off_until_a_key_is_set(tmp_path, method, path):
    client, _, _ = make_client(tmp_path, "")
    body = {"json": {"reviewer": "ana"}} if method == "post" else {}
    response = getattr(client, method)(path, headers={"X-API-Key": ""}, **body)
    assert response.status_code == 503


def test_staff_key_lets_a_reviewer_see_and_approve(tmp_path):
    client, db, approval_id = make_client(tmp_path, STAFF_KEY)
    staff = {"X-API-Key": STAFF_KEY}

    assert client.get("/orders/CC-1002", headers=staff).json()["customer_email"]
    assert [a["id"] for a in client.get("/approvals", headers=staff).json()] == [approval_id]
    approved = client.post(
        f"/approvals/{approval_id}/approve", headers=staff, json={"reviewer": "  ana  "}
    )
    assert approved.status_code == 200
    assert approved.json()["decided_by"] == "ana"  # trimmed
    with db.reading() as conn:
        assert get_order(conn, "CC-1002").refunded_amount == 148.0


@pytest.mark.parametrize("reviewer", ["", "   "])
def test_blank_reviewer_name_is_refused(tmp_path, reviewer):
    client, db, approval_id = make_client(tmp_path, STAFF_KEY)
    staff = {"X-API-Key": STAFF_KEY}

    response = client.post(
        f"/approvals/{approval_id}/approve", headers=staff, json={"reviewer": reviewer}
    )
    assert response.status_code == 422
    with db.reading() as conn:
        assert get_order(conn, "CC-1002").refunded_amount == 0.0  # nothing ran


def _ticket_payload(**overrides) -> bytes:
    payload = {
        "event_id": "evt-auth-1",
        "ticket_id": "T-auth-1",
        "customer_email": "maya.patel@example.com",
        "subject": "Order question",
        "body": "Where is my order?",
    }
    payload.update(overrides)
    return json.dumps(payload).encode("utf-8")


def _sign_ticket(
    body: bytes, secret: str = WEBHOOK_SECRET, timestamp: int | None = None
) -> dict[str, str]:
    stamp = str(int(time.time()) if timestamp is None else timestamp)
    signed = b"v0:" + stamp.encode() + b":" + body
    signature = "v0=" + hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
    return {
        "Content-Type": "application/json",
        "X-Webhook-Timestamp": stamp,
        "X-Ticket-Signature": signature,
    }


def test_ticket_webhook_is_off_until_a_secret_is_set(tmp_path):
    settings = Settings(db_path=tmp_path / "support.db", _env_file=None)
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    client = TestClient(create_app(settings), raise_server_exceptions=False)
    body = _ticket_payload()

    response = client.post("/webhooks/ticket", content=body, headers=_sign_ticket(body))
    assert response.status_code == 503


def test_ticket_webhook_refuses_missing_wrong_tampered_and_stale_signatures(tmp_path):
    settings = Settings(
        db_path=tmp_path / "support.db",
        ticket_webhook_secret=WEBHOOK_SECRET,
        _env_file=None,
    )
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    client = TestClient(create_app(settings), raise_server_exceptions=False)
    body = _ticket_payload()

    # Missing headers
    assert (
        client.post(
            "/webhooks/ticket", content=body, headers={"Content-Type": "application/json"}
        ).status_code
        == 401
    )
    # Wrong secret
    assert (
        client.post(
            "/webhooks/ticket", content=body, headers=_sign_ticket(body, secret="wrong-secret")
        ).status_code
        == 401
    )
    # Tampered body
    headers = _sign_ticket(body)
    tampered = _ticket_payload(customer_email="daniel.reyes@example.com")
    assert client.post("/webhooks/ticket", content=tampered, headers=headers).status_code == 401
    # Replay older than 5 minutes
    stale = _sign_ticket(body, timestamp=int(time.time()) - 600)
    assert client.post("/webhooks/ticket", content=body, headers=stale).status_code == 401


def test_ticket_webhook_rejects_oversized_ticket_fields(tmp_path):
    settings = Settings(
        db_path=tmp_path / "support.db",
        ticket_webhook_secret=WEBHOOK_SECRET,
        _env_file=None,
    )
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    client = TestClient(create_app(settings), raise_server_exceptions=False)

    oversized_body = _ticket_payload(body="x" * 20_001)
    assert (
        client.post(
            "/webhooks/ticket", content=oversized_body, headers=_sign_ticket(oversized_body)
        ).status_code
        == 422
    )
    oversized_subject = _ticket_payload(subject="s" * 301)
    assert (
        client.post(
            "/webhooks/ticket",
            content=oversized_subject,
            headers=_sign_ticket(oversized_subject),
        ).status_code
        == 422
    )


def test_ticket_webhook_stops_streaming_oversized_chunked_body_early(tmp_path):
    settings = Settings(
        db_path=tmp_path / "support.db",
        ticket_webhook_secret=WEBHOOK_SECRET,
        _env_file=None,
    )
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    app = create_app(settings)

    chunks_read = 0
    response_status = None

    async def run_chunked_request():
        nonlocal chunks_read, response_status
        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/webhooks/ticket",
            "raw_path": b"/webhooks/ticket",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        }

        async def receive():
            nonlocal chunks_read
            if chunks_read < 100:  # 3.2 MB total if read completely
                chunks_read += 1
                return {
                    "type": "http.request",
                    "body": b"a" * (32 * 1024),
                    "more_body": chunks_read < 100,
                }
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            nonlocal response_status
            if message["type"] == "http.response.start":
                response_status = message["status"]

        await app(scope, receive, send)

    asyncio.run(run_chunked_request())
    assert response_status == 413
    # Stopped reading as soon as the 128 KB cap was crossed (5 x 32 KB = 160 KB).
    assert chunks_read == 5


@pytest.mark.parametrize("raw_body", [b'{"a":"\xff\xfe"}', b'{"event_id":NaN}'])
def test_ticket_webhook_returns_422_for_signed_malformed_utf8_or_nan(tmp_path, raw_body):
    settings = Settings(
        db_path=tmp_path / "support.db",
        ticket_webhook_secret=WEBHOOK_SECRET,
        _env_file=None,
    )
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    client = TestClient(create_app(settings), raise_server_exceptions=False)

    response = client.post("/webhooks/ticket", content=raw_body, headers=_sign_ticket(raw_body))
    assert response.status_code == 422


def test_ticket_webhook_preserves_request_body_in_openapi(tmp_path):
    settings = Settings(db_path=tmp_path / "support.db", _env_file=None)
    schema = create_app(settings).openapi()
    post_op = schema["paths"]["/webhooks/ticket"]["post"]
    props = post_op["requestBody"]["content"]["application/json"]["schema"]["properties"]
    assert {"event_id", "ticket_id", "customer_email", "subject", "body"} <= set(props)
