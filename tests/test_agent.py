"""Offline tests for the agent loop and the ticket webhook.

A scripted model stands in for the OpenAI client. It plays back the tool calls each test gives
it, so the loop, the tools, the guardrails and the database are all real, and only the model is
fake. Every ticket goes in through POST /webhooks/ticket, the way a help desk would send it.
"""

import hashlib
import hmac
import json
import time
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from openai.types.responses import ResponseFunctionToolCall

from support_ops import agent
from support_ops.api import create_app
from support_ops.config import Settings
from support_ops.guardrails import decide_approval
from support_ops.store import Store, audit_for, get_order, list_actions, seed_demo_data

MAYA = "maya.patel@example.com"
WEBHOOK_SECRET = "test-only-webhook-secret"  # fake


class ScriptedModel:
    """Plays back one turn per model call. A turn is a list of (tool name, arguments), a string
    (the model answers in text instead of using a tool), an exception to raise, or a function
    that gets the last tool result and returns one of those."""

    def __init__(self, turns) -> None:
        self.turns = list(turns)
        self.requests = []  # the conversation sent on each call
        self.responses = self  # so model.responses.create(...) works like the real client

    def create(self, input, **_):
        self.requests.append(list(input))
        turn = self.turns.pop(0)
        if callable(turn):
            turn = turn(self.last_tool_result())
        if isinstance(turn, Exception):
            raise turn
        if isinstance(turn, str):
            output = [SimpleNamespace(type="message", content=turn)]
        else:
            output = [
                ResponseFunctionToolCall(
                    type="function_call",
                    name=name,
                    arguments=json.dumps(args),
                    call_id=f"call_{len(self.requests)}_{index}",
                )
                for index, (name, args) in enumerate(turn)
            ]
        return SimpleNamespace(
            output=output, usage=SimpleNamespace(input_tokens=100, output_tokens=10)
        )

    def last_tool_result(self) -> dict:
        """What the loop last told the model."""
        return json.loads(self.requests[-1][-1]["output"])


def refund(order_id: str, amount: float) -> list:
    return [("issue_refund", {"order_id": order_id, "amount": amount, "reason": "asked"})]


def finish(outcome: str, reply: str = "Hello from the shop.", approval_ids=()) -> list:
    arguments = {
        "outcome": outcome,
        "reply": reply,
        "approval_ids": list(approval_ids),
        "internal_note": "note for staff",
    }
    return [("finish_ticket", arguments)]


class Shop:
    """The app on a fresh demo database, with a scripted model behind it."""

    def __init__(self, folder: Path, monkeypatch, **overrides) -> None:
        overrides.setdefault("ticket_webhook_secret", WEBHOOK_SECRET)
        self.settings = Settings(
            db_path=folder / "support.db",
            trace_folder=folder / "traces",
            openai_api_key="test-only",  # fake
            _env_file=None,
            **overrides,
        )
        self.db = Store(self.settings.db_path)
        with self.db.transaction() as conn:
            seed_demo_data(conn)
        self.client = TestClient(create_app(self.settings), raise_server_exceptions=False)
        self.monkeypatch = monkeypatch

    def send(self, *turns, event_id="evt-1", ticket_id="T-1", sender=MAYA):
        """Post one ticket. Returns the response and the model, to see what it was sent."""
        model = ScriptedModel(turns)
        self.monkeypatch.setattr(agent, "OpenAI", lambda **_: model)
        ticket = {
            "event_id": event_id,
            "ticket_id": ticket_id,
            "customer_email": sender,
            "subject": "Help with my order",
            "body": "Please refund me.",
        }
        body = json.dumps(ticket).encode("utf-8")
        stamp = str(int(time.time()))
        signed = b"v0:" + stamp.encode() + b":" + body
        signature = (
            "v0="
            + hmac.new(
                self.settings.ticket_webhook_secret.encode(), signed, hashlib.sha256
            ).hexdigest()
        )
        headers = {
            "Content-Type": "application/json",
            "X-Webhook-Timestamp": stamp,
            "X-Ticket-Signature": signature,
        }
        return self.client.post("/webhooks/ticket", content=body, headers=headers), model

    def refunded(self, order_id: str) -> float:
        with self.db.reading() as conn:
            return get_order(conn, order_id).refunded_amount

    def waiting(self) -> list[str]:
        with self.db.reading() as conn:
            return [action.id for action in list_actions(conn, status="pending_approval")]

    def events(self, ticket_id="T-1") -> list[str]:
        with self.db.reading() as conn:
            return [entry.event_type for entry in audit_for(conn, ticket_id)]


@pytest.fixture
def shop(tmp_path, monkeypatch) -> Shop:
    return Shop(tmp_path, monkeypatch)


# The loop and the webhook


def test_small_refund_runs_and_the_ticket_is_resolved(shop):
    response, model = shop.send(
        [("lookup_customer_orders", {})],
        refund("CC-1001", 34.0),
        finish("resolved", "Your $34 refund is done."),
    )

    assert response.status_code == 200
    result = response.json()
    assert (result["outcome"], result["stopped"]) == ("resolved", "finished")
    assert result["reply"] == "Your $34 refund is done."
    assert [action["status"] for action in result["actions"]] == ["executed"]
    assert (result["steps"], result["input_tokens"], result["output_tokens"]) == (3, 300, 30)
    assert shop.refunded("CC-1001") == 34.0
    assert shop.events() == ["ticket_received", "action_executed", "ticket_finished"]
    # The model saw each tool result before its next turn.
    assert model.last_tool_result()["status"] == "executed"


def test_large_refund_waits_and_nothing_moves(shop):
    response, _ = shop.send(
        refund("CC-1002", 148.0),
        lambda result: finish("pending_approval", approval_ids=[result["approval_id"]]),
    )

    result = response.json()
    assert result["outcome"] == "pending_approval"
    assert result["approval_ids"] == [result["actions"][0]["approval_id"]]
    assert shop.refunded("CC-1002") == 0.0


def test_ticket_cannot_close_as_resolved_while_a_refund_waits(shop):
    response, model = shop.send(
        refund("CC-1002", 148.0),
        finish("resolved", "Your refund is done."),
        lambda _: finish("pending_approval", approval_ids=shop.waiting()),
    )

    assert "waiting for approval" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "pending_approval"


def test_repeated_event_returns_the_first_result_and_calls_no_model(shop):
    first, _ = shop.send(refund("CC-1001", 34.0), finish("resolved", "Your $34 refund is done."))
    repeat, model = shop.send()  # an empty script: any model call would fail

    assert repeat.status_code == 200
    assert model.requests == []
    assert repeat.json() == first.json() | {
        "duplicate": True,
        "steps": 0,
        "input_tokens": 0,
        "output_tokens": 0,
    }
    assert shop.refunded("CC-1001") == 34.0


def test_same_ticket_under_a_new_event_id_refunds_once(shop):
    script = [refund("CC-1001", 34.0), finish("resolved")]
    first, _ = shop.send(*script, event_id="evt-1")
    second, _ = shop.send(*script, event_id="evt-2")

    assert second.json()["duplicate"] is False  # a new event, so the agent runs again
    assert second.json()["actions"][0]["action_id"] == first.json()["actions"][0]["action_id"]
    assert shop.refunded("CC-1001") == 34.0


def test_crashed_run_can_be_retried_without_a_second_refund(shop):
    crashed, _ = shop.send(refund("CC-1001", 34.0), RuntimeError("connection reset"))
    assert crashed.status_code == 500
    assert "ticket_failed" in shop.events()

    retried, _ = shop.send(refund("CC-1001", 34.0), finish("resolved"))  # the same event id
    assert retried.json()["outcome"] == "resolved"
    assert retried.json()["duplicate"] is False
    assert shop.refunded("CC-1001") == 34.0


def test_model_that_answers_in_text_is_told_to_use_finish_ticket(shop):
    response, model = shop.send("We are open until six.", finish("resolved"))

    assert model.requests[-1][-1] == {"role": "user", "content": "Finish by calling finish_ticket."}
    assert response.json()["steps"] == 2


def test_finish_in_the_same_turn_as_an_action_is_refused(shop):
    # The model can't know how the refund went if it writes the reply at the same time.
    response, model = shop.send(
        finish("resolved", "Your $34 refund is done.") + refund("CC-1001", 34.0),
        finish("resolved", "Your $34 refund is done."),
    )

    assert "Read the other tool results first" in model.last_tool_result()["error"]
    assert response.json()["steps"] == 2
    assert shop.refunded("CC-1001") == 34.0


# Closing a ticket: the outcome has to match what happened to the actions


def test_refused_refund_cannot_be_closed_as_resolved(shop):
    response, model = shop.send(
        refund("CC-1001", 999.0),
        finish("resolved", "Your $999 refund is done."),
        finish("declined", "I can't refund $999 on this order."),
    )

    problem = model.last_tool_result()["error"]
    assert "issue_refund on CC-1001: denied" in problem
    assert response.json()["outcome"] == "declined"
    assert response.json()["reply"] == "I can't refund $999 on this order."
    assert shop.refunded("CC-1001") == 0.0


def test_corrected_refund_that_ran_can_be_resolved(shop):
    response, _ = shop.send(refund("CC-1001", 999.0), refund("CC-1001", 34.0), finish("resolved"))

    assert [action["status"] for action in response.json()["actions"]] == ["denied", "executed"]
    assert response.json()["outcome"] == "resolved"
    assert response.json()["steps"] == 3  # accepted first time


def test_one_refusal_among_several_actions_still_blocks_resolved(shop):
    response, model = shop.send(
        refund("CC-1001", 34.0),  # runs
        refund("CC-1002", 999.0),  # refused
        finish("resolved", "Both refunds are done."),
        finish("declined", "I refunded the mugs, but not the duvet cover."),
    )

    problem = model.last_tool_result()["error"]
    assert "CC-1002" in problem and "CC-1001" not in problem
    assert response.json()["outcome"] == "declined"


def test_write_that_failed_cannot_be_closed_as_resolved(shop, monkeypatch):
    def locked(*_):
        raise RuntimeError("database is locked")

    monkeypatch.setattr("support_ops.guardrails.request_action", locked)
    response, model = shop.send(
        refund("CC-1001", 34.0), finish("resolved", "Your refund is done."), finish("escalated")
    )

    assert "issue_refund on CC-1001: failed" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "escalated"


def test_ticket_cannot_be_declined_after_everything_ran(shop):
    response, model = shop.send(
        refund("CC-1001", 34.0), finish("declined", "Sorry, no."), finish("resolved")
    )

    assert "Everything you asked for ran" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "resolved"


@pytest.mark.parametrize("amount", [34.0, 999.0])  # one runs, one is refused
def test_a_ticket_can_always_be_handed_to_a_person_when_nothing_waits(shop, amount):
    response, _ = shop.send(refund("CC-1001", amount), finish("escalated"))

    assert response.json()["outcome"] == "escalated"
    assert response.json()["steps"] == 2


def test_refund_rejected_by_a_person_mid_run_cannot_be_resolved(shop):
    def reject_then_resolve(result):
        decide_approval(shop.db, shop.settings, result["approval_id"], False, "kim", "no photos")
        return finish("resolved", "Your refund is done.")

    response, model = shop.send(refund("CC-1002", 148.0), reject_then_resolve, finish("declined"))

    assert "issue_refund on CC-1002: rejected" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "declined"


def test_refusal_on_an_earlier_message_does_not_block_a_later_one(shop):
    shop.send(refund("CC-1001", 999.0), finish("declined"), event_id="evt-1")
    # The customer writes back on the same ticket with a plain question.
    later, _ = shop.send(finish("resolved", "We're open until six."), event_id="evt-2")

    assert later.json()["outcome"] == "resolved"
    assert later.json()["steps"] == 1


@pytest.mark.parametrize("order_id", [["CC-1001"], {"id": "CC-1001"}, 1001, None])
def test_order_id_that_is_not_text_does_not_crash_the_run(shop, order_id):
    response, model = shop.send(refund(order_id, 34.0), finish("declined"))

    assert "order_id must be text" in model.last_tool_result()["error"]
    assert response.status_code == 200
    assert response.json()["outcome"] == "declined"
    assert response.json()["actions"] == []


def test_call_with_a_bad_amount_is_not_counted_as_an_action(shop):
    response, model = shop.send(refund("CC-1001", "lots"), finish("resolved"))

    assert "could not convert" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "resolved"
    assert response.json()["actions"] == []


def test_bad_repeat_does_not_hide_a_refund_that_ran(shop):
    response, model = shop.send(
        refund("CC-1001", 34.0),
        refund("CC-1001", "lots"),
        finish("declined", "Sorry, no refund."),
        finish("resolved", "Your $34 refund is done."),
    )

    assert "Everything you asked for ran" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "resolved"
    assert response.json()["steps"] == 4  # resolved is accepted first time
    assert shop.refunded("CC-1001") == 34.0


def lock_database(monkeypatch) -> None:
    """Make every later write crash inside the guardrails, as a locked database would."""

    def locked(*_):
        raise RuntimeError("database is locked")

    monkeypatch.setattr("support_ops.guardrails.request_action", locked)


def test_crash_on_a_repeat_does_not_hide_a_refund_that_ran(shop, monkeypatch):
    def lock_then_repeat(_):
        lock_database(monkeypatch)
        return refund("CC-1001", 34.0)

    response, model = shop.send(
        refund("CC-1001", 34.0), lock_then_repeat, finish("declined"), finish("resolved")
    )

    assert [action["status"] for action in response.json()["actions"]] == ["executed", "failed"]
    assert "Everything you asked for ran" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "resolved"


def test_crash_on_a_repeat_does_not_hide_a_persons_decision(shop, monkeypatch):
    def approve_then_lock(result):
        decide_approval(shop.db, shop.settings, result["approval_id"], True, "kim", "ok")
        lock_database(monkeypatch)
        return refund("CC-1002", 148.0)

    response, model = shop.send(
        refund("CC-1002", 148.0), approve_then_lock, finish("declined"), finish("resolved")
    )

    assert "Everything you asked for ran" in model.last_tool_result()["error"]
    assert response.json()["outcome"] == "resolved"
    assert shop.refunded("CC-1002") == 148.0


# Running out of steps


def test_step_limit_keeps_the_waiting_refund_and_sends_a_holding_reply(tmp_path, monkeypatch):
    shop = Shop(tmp_path, monkeypatch, max_steps=2)
    response, _ = shop.send(refund("CC-1002", 148.0), [("lookup_customer_orders", {})])

    result = response.json()
    assert (result["outcome"], result["stopped"]) == ("escalated", "step limit")
    assert result["approval_ids"] == shop.waiting() != []
    assert "member of our team" in result["reply"]
    assert "waiting for a staff member" in result["reply"]
    assert shop.refunded("CC-1002") == 0.0

    # The help desk may deliver the event again. It gets the same reply, not a blank one.
    repeat, _ = shop.send()
    assert repeat.json()["duplicate"] is True
    assert repeat.json()["reply"] == result["reply"]
    assert repeat.json()["approval_ids"] == result["approval_ids"]


def test_model_that_insists_on_a_false_outcome_is_handed_to_a_person(tmp_path, monkeypatch):
    shop = Shop(tmp_path, monkeypatch, max_steps=3)
    lie = finish("resolved", "Your $999 refund is done.")
    response, _ = shop.send(refund("CC-1001", 999.0), lie, lie)

    result = response.json()
    assert (result["outcome"], result["stopped"]) == ("escalated", "step limit")
    assert result["approval_ids"] == []
    assert "member of our team" in result["reply"]
    assert "refund" not in result["reply"]  # nothing is waiting, so nothing is promised


def test_handle_ticket_never_runs_agent_unless_event_claim_is_new(shop, monkeypatch):
    monkeypatch.setattr(agent.store, "claim_event", lambda *_: ("failed", '{"error": "x"}'))
    response, model = shop.send()  # empty script: any model call would crash

    assert response.status_code == 200
    assert model.requests == []
    assert response.json()["stopped"] == "already running"
    assert response.json()["duplicate"] is True
