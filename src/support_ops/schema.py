"""The shapes of the data that moves through the service: tickets, actions, results."""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Outcome = Literal["resolved", "pending_approval", "declined", "escalated"]


class IncomingTicket(BaseModel):
    """What the help desk sends to the webhook."""

    model_config = ConfigDict(extra="forbid")

    event_id: str = Field(min_length=1, max_length=128)  # repeated on retried delivery
    ticket_id: str = Field(min_length=1, max_length=128)
    customer_email: str = Field(min_length=3, max_length=254)  # sender checked by the help desk
    subject: str = Field(max_length=300)
    body: str = Field(max_length=20_000)


class ActionType(StrEnum):
    """The three things the agent can change. Each one goes through guardrails.py."""

    ISSUE_REFUND = "issue_refund"
    UPDATE_SHIPPING_ADDRESS = "update_shipping_address"
    ISSUE_STORE_CREDIT = "issue_store_credit"


class TicketResolution(BaseModel):
    """The arguments of finish_ticket: how the ticket ended and the reply to the customer."""

    # extra="forbid" makes the JSON schema say additionalProperties: false, which OpenAI's
    # strict mode requires.
    model_config = ConfigDict(extra="forbid")

    outcome: Outcome
    reply: str
    approval_ids: list[str]  # every action on this ticket still waiting for a person
    internal_note: str  # for staff: what was checked and decided


class OrderRecord(BaseModel):
    id: str
    customer_email: str
    customer_name: str
    customer_tier: str  # standard or vip
    status: str  # processing, shipped, delivered or cancelled
    items: str
    total_amount: float
    refunded_amount: float
    store_credit_issued: float
    final_sale: bool
    shipping_address: str
    tracking_number: str | None
    delivered_at: str | None
    created_at: str


class ApprovalRecord(BaseModel):
    """One row of the actions table: a write the agent asked for, and what happened to it."""

    id: str
    ticket_id: str
    order_id: str
    action_type: ActionType
    args: dict
    # executed, pending_approval, approved_and_executed, rejected or blocked
    status: str
    policy_rule: str
    reason: str
    decided_by: str | None
    decision_note: str | None
    created_at: str
    decided_at: str | None


class AuditEntry(BaseModel):
    id: int
    ticket_id: str
    event_type: str
    actor: str
    details: dict
    created_at: str


class RunResult(BaseModel):
    event_id: str
    ticket_id: str
    outcome: Outcome | None  # None only when another worker is still handling this event
    reply: str = ""
    approval_ids: list[str] = []
    actions: list[dict] = []  # what each write tool call came back with
    steps: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    stopped: str  # "finished", "step limit" or "already running"
    duplicate: bool = False  # True when this delivery repeated an event already handled
    trace_file: str = ""
