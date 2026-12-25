"""Offline tests for the tools the model calls, on the demo SQLite database."""

import json

import pytest

from support_ops.config import Settings
from support_ops.schema import IncomingTicket
from support_ops.store import Store, get_order, seed_demo_data
from support_ops.tools import NOT_FOUND, TOOLS, SupportTools


@pytest.fixture
def tools(tmp_path) -> SupportTools:
    """The tools for a ticket from Maya, who owns CC-1001 ($34) and CC-1002 ($148)."""
    settings = Settings(db_path=tmp_path / "support.db", _env_file=None)
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    ticket = IncomingTicket(
        event_id="evt-1",
        ticket_id="T-1",
        customer_email="maya.patel@example.com",
        subject="Hello",
        body="Hello",
    )
    return SupportTools(db, settings, ticket)


def call(tools: SupportTools, name: str, **args) -> dict:
    return tools.run(name, json.dumps(args))


def test_lookup_lists_only_the_senders_orders(tools):
    found = call(tools, "lookup_customer_orders")

    assert found["customer"] == {"name": "Maya Patel", "tier": "standard"}
    assert {order["id"] for order in found["orders"]} == {"CC-1001", "CC-1002"}
    assert "customer_email" not in found["orders"][0]


def test_order_details_do_the_sums_for_the_model(tools):
    call(tools, "issue_refund", order_id="CC-1002", amount=40.0, reason="flaw")
    order = call(tools, "get_order_details", order_id="CC-1002")

    assert order["refundable_amount"] == 108.0
    assert order["days_since_delivery"] == 9


def test_another_customers_order_looks_the_same_as_a_missing_one(tools):
    assert call(tools, "get_order_details", order_id="CC-1009") == {"error": NOT_FOUND}
    assert call(tools, "get_order_details", order_id="CC-9999") == {"error": NOT_FOUND}


def test_policy_search_returns_the_matching_section(tools):
    sections = call(tools, "search_policy", query="shipping address")["sections"]

    assert sections[0]["section"] == "Shipping address changes"


def test_write_tools_go_through_the_guardrails_and_are_recorded(tools):
    small = call(tools, "issue_refund", order_id="CC-1001", amount=34.0, reason="cracked")
    large = call(tools, "issue_refund", order_id="CC-1002", amount=148.0, reason="too thin")
    late = call(tools, "update_shipping_address", order_id="CC-1001", new_address="X", reason="")

    assert [small["status"], large["status"], late["status"]] == [
        "executed",
        "pending_approval",
        "denied",
    ]
    assert [action["status"] for action in tools.actions] == [
        "executed",
        "pending_approval",
        "denied",
    ]
    with tools.db.reading() as conn:
        assert get_order(conn, "CC-1001").refunded_amount == 34.0
        assert get_order(conn, "CC-1002").refunded_amount == 0.0


@pytest.mark.parametrize(
    "name, arguments",
    [
        ("issue_refund", "not json"),
        ("issue_refund", '{"amount": 34}'),  # no order_id
        ("issue_refund", '{"order_id": "CC-1001", "amount": "lots"}'),
        ("delete_order", '{"order_id": "CC-1001"}'),
    ],
)
def test_a_bad_call_comes_back_as_an_error_and_changes_nothing(tools, name, arguments):
    assert "error" in tools.run(name, arguments)
    with tools.db.reading() as conn:
        assert get_order(conn, "CC-1001").refunded_amount == 0.0


def test_every_tool_description_is_strict():
    # OpenAI's strict mode needs every property required and no extra ones allowed.
    for tool in TOOLS:
        assert tool["strict"] is True
        assert tool["parameters"]["additionalProperties"] is False
        assert set(tool["parameters"]["required"]) == set(tool["parameters"]["properties"])


@pytest.mark.parametrize("tool_name", ["issue_refund", "issue_store_credit"])
@pytest.mark.parametrize("bad_amount", [True, False])
def test_bool_amount_is_rejected_before_float_conversion(tools, tool_name, bad_amount):
    result = call(tools, tool_name, order_id="CC-1001", amount=bad_amount, reason="asked")

    assert "error" in result
    assert tools.actions == []
    with tools.db.reading() as conn:
        order = get_order(conn, "CC-1001")
        assert (order.refunded_amount, order.store_credit_issued) == (0.0, 0.0)
