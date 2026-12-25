"""Offline tests for the Slack approval buttons: signature, replay window and repeated clicks.

The fixtures are real Slack block_actions payloads with the ids replaced by made-up ones. Each
test signs the request the way Slack does, then posts it to the app.
"""

import hashlib
import hmac
import json
import time
from pathlib import Path
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

from support_ops.api import create_app
from support_ops.config import Settings
from support_ops.guardrails import request_action
from support_ops.schema import ActionType
from support_ops.slack import BadSignature, verify_signature
from support_ops.store import Store, audit_for, get_action, get_order, seed_demo_data

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SECRET = "test-only-" + "x" * 32  # fake


@pytest.fixture
def app(tmp_path: Path):
    settings = Settings(
        db_path=tmp_path / "support.db", slack_signing_secret=SECRET, _env_file=None
    )
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    # A $148 refund waiting for a person, which the Slack click will decide.
    queued = request_action(
        db, settings, "T-1", "maya.patel@example.com", ActionType.ISSUE_REFUND, "CC-1002",
        {"amount": 148.0},
    )  # fmt: skip
    return TestClient(create_app(settings)), db, queued["approval_id"]


def click_body(fixture: str, approval_id: str) -> bytes:
    payload = json.loads((FIXTURES / fixture).read_text(encoding="utf-8"))
    payload["actions"][0]["value"] = approval_id
    # Slack sends the JSON as a form field called payload.
    return urlencode({"payload": json.dumps(payload)}).encode()


def slack_headers(body: bytes, timestamp: int | None = None, secret: str = SECRET) -> dict:
    stamp = str(int(time.time()) if timestamp is None else timestamp)
    signed = b"v0:" + stamp.encode() + b":" + body
    signature = "v0=" + hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
    return {
        "Content-Type": "application/x-www-form-urlencoded",
        "X-Slack-Request-Timestamp": stamp,
        "X-Slack-Signature": signature,
    }


def post(client: TestClient, body: bytes, headers: dict):
    return client.post("/webhooks/slack/interactions", content=body, headers=headers)


def refunded(db: Store) -> float:
    with db.reading() as conn:
        return get_order(conn, "CC-1002").refunded_amount


def test_signed_approve_click_runs_the_refund(app):
    client, db, approval_id = app
    body = click_body("slack_approve_click.json", approval_id)

    response = post(client, body, slack_headers(body))

    assert response.status_code == 200
    assert response.json() == {
        "approval_id": approval_id,
        "status": "approved_and_executed",
        "duplicate": False,
    }
    assert refunded(db) == 148.0
    with db.reading() as conn:
        assert get_action(conn, approval_id).decided_by == "slack:kim.reviewer"


def test_signed_reject_click_changes_nothing(app):
    client, db, approval_id = app
    body = click_body("slack_reject_click.json", approval_id)

    response = post(client, body, slack_headers(body))

    assert response.json()["status"] == "rejected"
    assert refunded(db) == 0.0


def test_tampered_payload_is_refused(app):
    client, db, approval_id = app
    # Signed as a reject click, then changed to an approve click on the way.
    signed_body = click_body("slack_reject_click.json", approval_id)
    sent_body = click_body("slack_approve_click.json", approval_id)

    response = post(client, sent_body, slack_headers(signed_body))

    assert response.status_code == 401
    assert response.json()["detail"] == "The signature doesn't match."
    with db.reading() as conn:
        assert get_action(conn, approval_id).status == "pending_approval"


def test_wrong_secret_and_missing_headers_are_refused(app):
    client, db, approval_id = app
    body = click_body("slack_approve_click.json", approval_id)

    wrong_secret = post(client, body, slack_headers(body, secret="test-only-" + "y" * 32))
    no_headers = post(client, body, {"Content-Type": "application/x-www-form-urlencoded"})

    assert wrong_secret.status_code == 401
    assert no_headers.status_code == 401
    assert refunded(db) == 0.0


def test_signature_with_an_accented_letter_is_refused_not_a_crash(app):
    client, db, approval_id = app
    body = click_body("slack_approve_click.json", approval_id)
    headers = slack_headers(body) | {"X-Slack-Signature": "v0=é".encode()}

    response = post(client, body, headers)

    assert response.status_code == 401
    assert response.json()["detail"] == "The signature doesn't match."
    assert refunded(db) == 0.0


def test_stale_timestamp_replay_is_refused(app):
    client, db, approval_id = app
    body = click_body("slack_approve_click.json", approval_id)
    # A correctly signed request from six minutes ago, as if copied off the network and replayed.
    six_minutes_ago = int(time.time()) - 6 * 60

    response = post(client, body, slack_headers(body, timestamp=six_minutes_ago))

    assert response.status_code == 401
    assert response.json()["detail"] == "The request is more than five minutes old."
    assert refunded(db) == 0.0


@pytest.mark.parametrize("digits", [400, 5000])  # too big for a float, too long for int()
def test_enormous_timestamp_is_refused_not_a_crash(app, digits):
    client, db, approval_id = app
    body = click_body("slack_approve_click.json", approval_id)

    response = post(client, body, slack_headers(body, timestamp="9" * digits))

    assert response.status_code == 401
    assert refunded(db) == 0.0


def test_duplicate_delivery_is_decided_once(app):
    client, db, approval_id = app
    body = click_body("slack_approve_click.json", approval_id)
    headers = slack_headers(body)

    first = post(client, body, headers)
    second = post(client, body, headers)

    assert first.json()["duplicate"] is False
    assert second.status_code == 200
    assert second.json() == {
        "approval_id": approval_id,
        "status": "approved_and_executed",
        "duplicate": True,
    }
    assert refunded(db) == 148.0
    with db.reading() as conn:
        decisions = [e for e in audit_for(conn, "T-1") if e.event_type.startswith("approval_")]
    assert len(decisions) == 1


def test_unknown_approval_is_404(app):
    client, _, _ = app
    body = click_body("slack_approve_click.json", "act_missing")

    assert post(client, body, slack_headers(body)).status_code == 404


def test_verify_signature_on_a_slash_command_body():
    body = b"token=xyz&team_id=T1&command=%2Fwebhook-collect"
    now = str(int(time.time()))
    good = "v0=" + hmac.new(b"secret", b"v0:" + now.encode() + b":" + body, "sha256").hexdigest()

    verify_signature("secret", now, body, good)  # no error
    with pytest.raises(BadSignature):
        verify_signature("secret", "not-a-number", body, good)


def test_slack_route_is_off_without_a_secret(tmp_path: Path):
    settings = Settings(db_path=tmp_path / "support.db", _env_file=None)
    client = TestClient(create_app(settings))

    response = client.post("/webhooks/slack/interactions", content=b"payload=%7B%7D")

    assert response.status_code == 503


def test_malformed_json_payload_returns_400(app):
    client, _, _ = app
    body = b"payload=null"

    assert post(client, body, slack_headers(body)).status_code == 400


@pytest.mark.parametrize("bad_value", [None, "", "   ", 123, ["act_1"], {"id": "act_1"}])
def test_non_string_or_blank_button_value_returns_400(app, bad_value):
    client, _, _ = app
    body = click_body("slack_approve_click.json", bad_value)

    response = post(client, body, slack_headers(body))

    assert response.status_code == 400
