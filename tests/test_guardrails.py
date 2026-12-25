"""Offline tests for the plain-Python guardrails, approvals and SQLite idempotency."""

import json
import math
from datetime import date, timedelta
from pathlib import Path

import pytest

from support_ops.agent import read_resolution
from support_ops.config import Settings
from support_ops.guardrails import (
    AlreadyDecided,
    ApprovalNotFound,
    check_action,
    decide_approval,
    request_action,
)
from support_ops.schema import ActionType, OrderRecord
from support_ops.store import Store, claim_event, finish_event, get_order, seed_demo_data


def make_settings() -> Settings:
    return Settings(
        auto_refund_limit=50.0,
        auto_credit_limit=25.0,
        return_window_days=30,
        _env_file=None,
    )


def make_order(**overrides) -> OrderRecord:
    today = date.today()
    data = {
        "id": "CC-1001",
        "customer_email": "maya.patel@example.com",
        "customer_name": "Maya Patel",
        "customer_tier": "standard",
        "status": "delivered",
        "items": "Stoneware mug set (2)",
        "total_amount": 100.0,
        "refunded_amount": 0.0,
        "store_credit_issued": 0.0,
        "final_sale": False,
        "shipping_address": "18 Willow Lane, Portland, OR 97205",
        "tracking_number": "1Z84A6201",
        "delivered_at": (today - timedelta(days=5)).isoformat(),
        "created_at": (today - timedelta(days=10)).isoformat(),
    }
    data.update(overrides)
    return OrderRecord(**data)


def make_store(tmp_path: Path) -> Store:
    db = Store(tmp_path / "support.db")
    with db.transaction() as conn:
        seed_demo_data(conn)
    return db


def test_ownership_denies_missing_and_other_customers_order_identically():
    settings = make_settings()
    other_order = make_order(customer_email="tom.okafor@example.com")

    missing = check_action(
        None, "maya.patel@example.com", ActionType.ISSUE_REFUND, {"amount": 20.0}, settings
    )
    wrong_owner = check_action(
        other_order, "maya.patel@example.com", ActionType.ISSUE_REFUND, {"amount": 20.0}, settings
    )

    assert missing.verdict == "deny"
    assert missing.policy_rule == "ownership"
    assert wrong_owner == missing


def test_refund_limits_and_policy_denials():
    settings = make_settings()
    order = make_order(total_amount=200.0)

    small = check_action(
        order, order.customer_email, ActionType.ISSUE_REFUND, {"amount": 34.0}, settings
    )
    at_limit = check_action(
        order, order.customer_email, ActionType.ISSUE_REFUND, {"amount": 50.0}, settings
    )
    large = check_action(
        order, order.customer_email, ActionType.ISSUE_REFUND, {"amount": 148.0}, settings
    )

    assert (small.verdict, small.policy_rule) == ("allow", "refund.auto")
    assert (at_limit.verdict, at_limit.policy_rule) == ("require_approval", "refund.needs_approval")
    assert (large.verdict, large.policy_rule) == ("require_approval", "refund.needs_approval")

    final_sale = check_action(
        make_order(final_sale=True),
        order.customer_email,
        ActionType.ISSUE_REFUND,
        {"amount": 20.0},
        settings,
    )
    assert (final_sale.verdict, final_sale.policy_rule) == ("deny", "refund.final_sale")

    old_delivery = (date.today() - timedelta(days=45)).isoformat()
    past_window = check_action(
        make_order(delivered_at=old_delivery),
        order.customer_email,
        ActionType.ISSUE_REFUND,
        {"amount": 20.0},
        settings,
    )
    assert (past_window.verdict, past_window.policy_rule) == ("deny", "refund.return_window")

    over_balance = check_action(
        make_order(total_amount=58.0, refunded_amount=58.0),
        order.customer_email,
        ActionType.ISSUE_REFUND,
        {"amount": 10.0},
        settings,
    )
    assert (over_balance.verdict, over_balance.policy_rule) == ("deny", "refund.over_balance")

    for bad_amount in (0.0, -5.0, math.nan, math.inf):
        bad = check_action(
            order, order.customer_email, ActionType.ISSUE_REFUND, {"amount": bad_amount}, settings
        )
        assert (bad.verdict, bad.policy_rule) == ("deny", "refund.amount")


def test_address_and_store_credit_rules():
    settings = make_settings()

    processing = check_action(
        make_order(status="processing"),
        "maya.patel@example.com",
        ActionType.UPDATE_SHIPPING_ADDRESS,
        {"new_address": "99 Oak St"},
        settings,
    )
    shipped = check_action(
        make_order(status="shipped"),
        "maya.patel@example.com",
        ActionType.UPDATE_SHIPPING_ADDRESS,
        {"new_address": "99 Oak St"},
        settings,
    )
    delivered = check_action(
        make_order(status="delivered"),
        "maya.patel@example.com",
        ActionType.UPDATE_SHIPPING_ADDRESS,
        {"new_address": "99 Oak St"},
        settings,
    )
    blank = check_action(
        make_order(status="processing"),
        "maya.patel@example.com",
        ActionType.UPDATE_SHIPPING_ADDRESS,
        {"new_address": "   "},
        settings,
    )

    assert processing.verdict == "allow"
    assert shipped.verdict == "require_approval"
    assert delivered.verdict == "deny"
    assert (blank.verdict, blank.policy_rule) == ("deny", "address.empty")

    small_credit = check_action(
        make_order(),
        "maya.patel@example.com",
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 25.0},
        settings,
    )
    big_credit = check_action(
        make_order(),
        "maya.patel@example.com",
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 40.0},
        settings,
    )
    over_max = check_action(
        make_order(),
        "maya.patel@example.com",
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 120.0},
        settings,
    )
    repeat_credit = check_action(
        make_order(store_credit_issued=15.0),
        "maya.patel@example.com",
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 10.0},
        settings,
    )

    assert small_credit.verdict == "allow"
    assert big_credit.verdict == "require_approval"
    assert (over_max.verdict, over_max.policy_rule) == ("deny", "credit.amount")
    assert (repeat_credit.verdict, repeat_credit.policy_rule) == ("deny", "credit.already_issued")


def test_request_action_idempotency_and_retry_after_block(tmp_path: Path):
    db = make_store(tmp_path)
    settings = make_settings()

    first = request_action(
        db,
        settings,
        "t-1",
        "maya.patel@example.com",
        ActionType.ISSUE_REFUND,
        "CC-1001",
        {"amount": 34.0},
    )
    repeat = request_action(
        db,
        settings,
        "t-1",
        "maya.patel@example.com",
        ActionType.ISSUE_REFUND,
        "CC-1001",
        {"amount": 34.0},
    )

    assert first["status"] == "executed"
    assert repeat["status"] == "executed"
    assert repeat["action_id"] == first["action_id"]
    with db.reading() as conn:
        assert get_order(conn, "CC-1001").refunded_amount == 34.0

    # A blocked request holds no idempotency key, so a corrected smaller refund can still run.
    too_big = request_action(
        db,
        settings,
        "t-2",
        "ruth.adeyemi@example.com",
        ActionType.ISSUE_REFUND,
        "CC-1009",
        {"amount": 99.0},
    )
    corrected = request_action(
        db,
        settings,
        "t-2",
        "ruth.adeyemi@example.com",
        ActionType.ISSUE_REFUND,
        "CC-1009",
        {"amount": 29.0},
    )
    assert too_big["status"] == "denied"
    assert corrected["status"] == "executed"


def test_approval_rechecks_order_and_prevents_double_decision(tmp_path: Path):
    db = make_store(tmp_path)
    settings = make_settings()

    queued = request_action(
        db,
        settings,
        "t-large",
        "maya.patel@example.com",
        ActionType.ISSUE_REFUND,
        "CC-1002",
        {"amount": 148.0},
    )
    assert queued["status"] == "pending_approval"

    approved = decide_approval(db, settings, queued["approval_id"], True, "isaac", "ok")
    assert approved.status == "approved_and_executed"
    with db.reading() as conn:
        assert get_order(conn, "CC-1002").refunded_amount == 148.0

    with pytest.raises(AlreadyDecided):
        decide_approval(db, settings, queued["approval_id"], True, "isaac", "second click")
    with pytest.raises(ApprovalNotFound):
        decide_approval(db, settings, "act_missing", True, "isaac", "missing")


def test_approval_blocks_when_order_balance_changed_before_review(tmp_path: Path):
    db = make_store(tmp_path)
    settings = make_settings()

    queued = request_action(
        db,
        settings,
        "t-1",
        "maya.patel@example.com",
        ActionType.ISSUE_REFUND,
        "CC-1002",
        {"amount": 148.0},
    )
    # Another ticket refunds part of the same order before a reviewer approves the queued $148.
    partial = request_action(
        db,
        settings,
        "t-2",
        "maya.patel@example.com",
        ActionType.ISSUE_REFUND,
        "CC-1002",
        {"amount": 40.0},
    )
    assert partial["status"] == "executed"

    decided = decide_approval(db, settings, queued["approval_id"], True, "isaac", "approved late")
    assert decided.status == "blocked"
    assert decided.policy_rule == "refund.over_balance"
    with db.reading() as conn:
        assert get_order(conn, "CC-1002").refunded_amount == 40.0


def test_small_refunds_on_separate_tickets_count_towards_the_order_limit(tmp_path: Path):
    db = make_store(tmp_path)
    settings = make_settings()

    # Each $49 is under the $50 limit on its own, and a new ticket gets a new idempotency key.
    # Only the first may run without a person, because the second takes the order to $98.
    results = [
        request_action(
            db,
            settings,
            ticket_id,
            "maya.patel@example.com",
            ActionType.ISSUE_REFUND,
            "CC-1002",
            {"amount": 49.0},
        )
        for ticket_id in ("t-1", "t-2", "t-3")
    ]

    assert [r["status"] for r in results] == ["executed", "pending_approval", "pending_approval"]
    assert results[1]["policy_rule"] == "refund.needs_approval"
    with db.reading() as conn:
        assert get_order(conn, "CC-1002").refunded_amount == 49.0


def test_webhook_event_claim_and_failed_retry(tmp_path: Path):
    db = make_store(tmp_path)

    with db.transaction() as conn:
        assert claim_event(conn, "evt-1", "t-1") == ("new", None)
        assert claim_event(conn, "evt-1", "t-1") == ("processing", None)
        finish_event(conn, "evt-1", "completed", '{"outcome":"resolved"}')
        assert claim_event(conn, "evt-1", "t-1") == ("completed", '{"outcome":"resolved"}')

        assert claim_event(conn, "evt-2", "t-2") == ("new", None)
        finish_event(conn, "evt-2", "failed", "")
        assert claim_event(conn, "evt-2", "t-2") == ("new", None)


def test_reused_ticket_id_does_not_give_another_customers_action(tmp_path: Path):
    """The idempotency key has no customer in it, so ownership must be checked first."""
    db = make_store(tmp_path)
    settings = make_settings()
    maya, tom = "maya.patel@example.com", "tom.okafor@example.com"
    refund = ActionType.ISSUE_REFUND
    paid = request_action(db, settings, "T-1", maya, refund, "CC-1001", {"amount": 34.0})
    queued = request_action(db, settings, "T-1", maya, refund, "CC-1002", {"amount": 148.0})
    assert (paid["status"], queued["status"]) == ("executed", "pending_approval")

    # Tom sends a ticket with Maya's ticket id and asks about her orders.
    for order_id in ["CC-1001", "CC-1002"]:
        seen = request_action(db, settings, "T-1", tom, refund, order_id, {"amount": 34.0})
        assert seen["status"] == "denied"
        assert seen["policy_rule"] == "ownership"
        assert "action_id" not in seen and "approval_id" not in seen

    # Maya's waiting approval is not required, or shown, when Tom's run finishes.
    declined = json.dumps(
        {"outcome": "declined", "reply": "No such order.", "approval_ids": [], "internal_note": ""}
    )
    resolution, problem = read_resolution(declined, db, "T-1", tom)
    assert problem == "" and resolution.outcome == "declined"
    _, problem = read_resolution(declined, db, "T-1", maya)
    assert queued["approval_id"] in problem  # for Maya it is still required


def test_approval_blocked_at_review_lets_a_corrected_refund_run(tmp_path: Path):
    db = make_store(tmp_path)
    settings = make_settings()
    maya, refund = "maya.patel@example.com", ActionType.ISSUE_REFUND

    queued = request_action(db, settings, "t-1", maya, refund, "CC-1002", {"amount": 148.0})
    # Another ticket refunds $40 first, so the queued $148 is more than the $108 left.
    request_action(db, settings, "t-2", maya, refund, "CC-1002", {"amount": 40.0})
    decided = decide_approval(db, settings, queued["approval_id"], True, "kim", "approved late")
    assert decided.status == "blocked"

    # The blocked $148 gave its key back, so $108 on the same ticket is a new request.
    corrected = request_action(db, settings, "t-1", maya, refund, "CC-1002", {"amount": 108.0})
    assert corrected["status"] == "pending_approval"
    assert corrected["approval_id"] != queued["approval_id"]
    approved = decide_approval(db, settings, corrected["approval_id"], True, "kim", "ok")
    assert approved.status == "approved_and_executed"
    with db.reading() as conn:
        assert get_order(conn, "CC-1002").refunded_amount == 148.0


def test_refund_rejected_by_a_person_cannot_be_asked_for_again(tmp_path: Path):
    db = make_store(tmp_path)
    settings = make_settings()
    maya, refund = "maya.patel@example.com", ActionType.ISSUE_REFUND

    queued = request_action(db, settings, "t-1", maya, refund, "CC-1002", {"amount": 148.0})
    decide_approval(db, settings, queued["approval_id"], False, "kim", "no")

    # A person said no, so the key stays taken and the agent can't try a smaller amount.
    again = request_action(db, settings, "t-1", maya, refund, "CC-1002", {"amount": 49.0})
    assert again["status"] == "rejected"


def test_claim_event_reattempts_update_on_read_committed_failed_race():
    """If another worker marks an event failed between UPDATE and SELECT, claim_event retries
    the conditional UPDATE instead of returning ('failed', ...) without flipping status."""

    class RaceOnceConn:
        def __init__(self) -> None:
            self.updates = 0

        def execute(self, sql: str, params=()):
            if sql.startswith("INSERT"):
                return type("R", (), {"rowcount": 0})()
            if sql.startswith("UPDATE"):
                self.updates += 1
                # First UPDATE sees processing (0 rows); second UPDATE wins the failed row.
                return type("R", (), {"rowcount": 1 if self.updates == 2 else 0})()
            return type(
                "R", (), {"fetchone": lambda self: {"status": "failed", "result_json": "{}"}}
            )()

    conn = RaceOnceConn()
    assert claim_event(conn, "evt-race", "T-1") == ("new", None)
    assert conn.updates == 2

    class AlwaysFailedRaceConn:
        def execute(self, sql: str, params=()):
            if sql.startswith(("INSERT", "UPDATE")):
                return type("R", (), {"rowcount": 0})()
            return type(
                "R", (), {"fetchone": lambda self: {"status": "failed", "result_json": "{}"}}
            )()

    # Never returns "failed" even if every retry loses a concurrent race.
    assert claim_event(AlwaysFailedRaceConn(), "evt-race", "T-1") == ("processing", None)


@pytest.mark.parametrize("bad_amount", [True, False])
def test_bool_amount_is_denied_for_refund_and_store_credit(tmp_path: Path, bad_amount):
    db = make_store(tmp_path)
    settings = make_settings()
    maya = "maya.patel@example.com"

    refund = request_action(
        db, settings, "t-bool-r", maya, ActionType.ISSUE_REFUND, "CC-1001", {"amount": bad_amount}
    )
    credit = request_action(
        db,
        settings,
        "t-bool-c",
        maya,
        ActionType.ISSUE_STORE_CREDIT,
        "CC-1001",
        {"amount": bad_amount},
    )

    assert (refund["status"], refund["policy_rule"]) == ("denied", "refund.amount")
    assert (credit["status"], credit["policy_rule"]) == ("denied", "credit.amount")
    with db.reading() as conn:
        order = get_order(conn, "CC-1001")
        assert (order.refunded_amount, order.store_credit_issued) == (0.0, 0.0)


def test_store_credit_denied_for_cancelled_and_fully_refunded_orders():
    settings = make_settings()
    email = "maya.patel@example.com"

    cancelled = check_action(
        make_order(status="cancelled"),
        email,
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 20.0},
        settings,
    )
    fully_refunded = check_action(
        make_order(total_amount=58.0, refunded_amount=58.0),
        email,
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 20.0},
        settings,
    )
    final_sale = check_action(
        make_order(final_sale=True),
        email,
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 20.0},
        settings,
    )
    zero_total = check_action(
        make_order(total_amount=0.0, refunded_amount=0.0),
        email,
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 20.0},
        settings,
    )
    partially_refunded = check_action(
        make_order(total_amount=100.0, refunded_amount=20.0),
        email,
        ActionType.ISSUE_STORE_CREDIT,
        {"amount": 20.0},
        settings,
    )

    assert (cancelled.verdict, cancelled.policy_rule) == ("deny", "credit.cancelled")
    assert (fully_refunded.verdict, fully_refunded.policy_rule) == (
        "deny",
        "credit.already_refunded",
    )
    assert (final_sale.verdict, final_sale.policy_rule) == ("allow", "credit.auto")
    assert (zero_total.verdict, zero_total.policy_rule) == ("allow", "credit.auto")
    assert (partially_refunded.verdict, partially_refunded.policy_rule) == ("allow", "credit.auto")
