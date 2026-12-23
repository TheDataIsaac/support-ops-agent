"""Offline tests for the staff key on the REST routes, and the reviewer name on approvals."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from support_ops.api import create_app
from support_ops.config import Settings
from support_ops.guardrails import request_action
from support_ops.schema import ActionType
from support_ops.store import Store, get_order, seed_demo_data

STAFF_KEY = "test-only-staff-key"  # fake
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
