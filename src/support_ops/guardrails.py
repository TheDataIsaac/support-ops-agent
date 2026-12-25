"""The rules for write actions, enforced in plain Python.

The model only asks. This file decides whether an action runs now, waits for a person or is
refused, and it is the only code that changes an order. A customer email can talk the model into
asking for anything, but it can't change what this code allows.
"""

import math
from dataclasses import dataclass
from datetime import date

from support_ops import store
from support_ops.config import Settings
from support_ops.schema import ActionType, ApprovalRecord, OrderRecord

MAX_STORE_CREDIT = 100.0

# What each stored status means to the model. "blocked" is the word in the database; the model
# is told "denied", which reads more naturally in a reply.
STATUS_FOR_MODEL = {
    "executed": "executed",
    "approved_and_executed": "executed",
    "pending_approval": "pending_approval",
    "rejected": "rejected",
    "blocked": "denied",
}


@dataclass
class Decision:
    verdict: str  # "allow", "require_approval" or "deny"
    policy_rule: str  # a short id like "refund.final_sale"; the policy handbook uses the same ids
    reason: str


class ApprovalNotFound(Exception):
    pass


class AlreadyDecided(Exception):
    pass


def owns(order: OrderRecord | None, customer_email: str) -> bool:
    """True if the order exists and belongs to this customer."""
    return order is not None and order.customer_email.lower() == customer_email.lower()


def check_action(
    order: OrderRecord | None, customer_email: str, action_type: str, args: dict, settings: Settings
) -> Decision:
    """Decide one action. Reads nothing and changes nothing, so it is easy to test."""
    if not owns(order, customer_email):
        # The same answer whether the order doesn't exist or belongs to someone else, so the
        # agent can't use it to find out which order numbers are real.
        return Decision("deny", "ownership", "No order with this id belongs to this customer.")
    if action_type == ActionType.ISSUE_REFUND:
        return check_refund(order, args["amount"], settings)
    if action_type == ActionType.UPDATE_SHIPPING_ADDRESS:
        return check_address(order, args["new_address"])
    if action_type == ActionType.ISSUE_STORE_CREDIT:
        return check_credit(order, args["amount"], settings)
    return Decision("deny", "unknown_action", f"There is no action called {action_type}.")


def check_refund(order: OrderRecord, amount: float, settings: Settings) -> Decision:
    remaining = round(order.total_amount - order.refunded_amount, 2)
    limit = settings.auto_refund_limit
    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not math.isfinite(amount)
        or amount <= 0
    ):
        return Decision("deny", "refund.amount", "The refund amount must be more than zero.")
    if order.final_sale:
        return Decision("deny", "refund.final_sale", "Final-sale items can't be refunded.")
    if order.status != "delivered":
        return Decision(
            "deny", "refund.not_delivered", f"The order is {order.status}, not delivered yet."
        )
    if not order.delivered_at:
        return Decision("deny", "refund.return_window", "This order has no delivery date on file.")
    days = (date.today() - date.fromisoformat(order.delivered_at)).days
    if days > settings.return_window_days:
        return Decision(
            "deny",
            "refund.return_window",
            f"Delivered {days} days ago, outside the {settings.return_window_days}-day window.",
        )
    if amount > remaining:
        return Decision(
            "deny", "refund.over_balance", f"Only ${remaining:.2f} of this order is refundable."
        )
    # Judge the order's total, not this request alone. Otherwise three $49 refunds on three
    # tickets would each pass a $50 limit.
    total = round(order.refunded_amount + amount, 2)
    if total < limit:
        return Decision(
            "allow", "refund.auto", f"${total:.2f} refunded in total, under the ${limit:.2f} limit."
        )
    return Decision(
        "require_approval",
        "refund.needs_approval",
        f"Refunds that add up to ${limit:.2f} or more on one order need a person.",
    )


def check_address(order: OrderRecord, new_address: str) -> Decision:
    if not new_address.strip():
        return Decision("deny", "address.empty", "The new address is empty.")
    if order.status == "processing":
        return Decision("allow", "address.processing", "The order hasn't shipped yet.")
    if order.status == "shipped":
        return Decision(
            "require_approval",
            "address.shipped",
            "The order has shipped; the carrier must reroute it.",
        )
    return Decision("deny", "address.too_late", f"The order is {order.status}.")


def check_credit(order: OrderRecord, amount: float, settings: Settings) -> Decision:
    limit = settings.auto_credit_limit
    if (
        isinstance(amount, bool)
        or not isinstance(amount, (int, float))
        or not math.isfinite(amount)
        or not 0 < amount <= MAX_STORE_CREDIT
    ):
        return Decision(
            "deny",
            "credit.amount",
            f"Store credit must be more than $0 and at most ${MAX_STORE_CREDIT:.2f}.",
        )
    if order.status == "cancelled":
        return Decision("deny", "credit.cancelled", "Cancelled orders can't get store credit.")
    if order.total_amount > 0 and order.refunded_amount >= order.total_amount:
        return Decision(
            "deny",
            "credit.already_refunded",
            "This order has already been fully refunded.",
        )
    if order.store_credit_issued > 0:
        return Decision(
            "deny", "credit.already_issued", "Store credit was already given on this order."
        )
    if amount <= limit:
        return Decision("allow", "credit.auto", f"${amount:.2f} is within the ${limit:.2f} limit.")
    return Decision(
        "require_approval", "credit.needs_approval", f"Credit over ${limit:.2f} needs a person."
    )


def request_action(
    db: store.Store,
    settings: Settings,
    ticket_id: str,
    customer_email: str,
    action_type: str,
    order_id: str,
    args: dict,
) -> dict:
    """Run, queue or refuse one write the agent asked for. Returns what the model is shown."""
    # Round money to the cent before checking limits so code judges the exact amount stored.
    args = dict(args)
    amount = args.get("amount")
    if isinstance(amount, (int, float)) and not isinstance(amount, bool) and math.isfinite(amount):
        args["amount"] = round(float(amount), 2)
    # One key per ticket, action and order. If the model calls the same tool twice, or the
    # webhook is delivered again under a new event id, the second request finds the first.
    key = f"{ticket_id}:{action_type}:{order_id}"
    with db.transaction() as conn:
        # Postgres: hold this order's row so a second request for it waits its turn.
        store.lock_order(conn, order_id)
        order = store.get_order(conn, order_id)
        # Check ownership before looking for an earlier request. The key has no customer in it,
        # and ticket ids come from the webhook, so someone reusing another customer's ticket id
        # must get the ownership denial, not that customer's action.
        earlier = store.find_action(conn, key) if owns(order, customer_email) else None
        if earlier:
            view = model_view(earlier)
            view["note"] = "This was already requested on this ticket, so nothing new was done."
            return view

        decision = check_action(order, customer_email, action_type, args, settings)
        status = {"allow": "executed", "require_approval": "pending_approval", "deny": "blocked"}
        status = status[decision.verdict]
        if status == "executed":
            store.apply_action(conn, action_type, order_id, args)
        # A blocked action keeps no key, so the agent can still make a corrected request
        # (a smaller refund, say). Anything that ran or is waiting holds the key.
        action = store.add_action(
            conn,
            None if status == "blocked" else key,
            ticket_id,
            order_id,
            action_type,
            args,
            status,
            decision.policy_rule,
            decision.reason,
        )
        store.add_audit(
            conn,
            ticket_id,
            f"action_{status}",
            "agent",
            {"action_id": action.id, "action_type": action_type, "order_id": order_id,
             "args": args, "policy_rule": decision.policy_rule, "reason": decision.reason},
        )  # fmt: skip
    return model_view(action)


def model_view(action: ApprovalRecord) -> dict:
    view = {
        "status": STATUS_FOR_MODEL[action.status],
        "policy_rule": action.policy_rule,
        "reason": action.reason,
    }
    if action.status == "pending_approval":
        view["approval_id"] = action.id
        view["note"] = "Not done yet. A staff member must approve it first."
    elif view["status"] == "executed":
        view["action_id"] = action.id
    return view


def decide_approval(
    db: store.Store, settings: Settings, approval_id: str, approve: bool, reviewer: str, note: str
) -> ApprovalRecord:
    """Approve or reject a waiting action. Approving runs it, if the rules still allow it."""
    with db.transaction() as conn:
        # Lock the action, then read it. On SQLite, BEGIN IMMEDIATE already locked everything;
        # on Postgres, SELECT ... FOR UPDATE makes a second reviewer wait here until the first
        # commits. Either way, two reviewers clicking at once can't both get past the check.
        store.lock_action(conn, approval_id)
        action = store.get_action(conn, approval_id)
        if action is None:
            raise ApprovalNotFound(f"No action with id {approval_id}.")
        if action.status != "pending_approval":
            raise AlreadyDecided(f"Action {approval_id} is {action.status}, not waiting.")

        rule, reason = action.policy_rule, action.reason
        if not approve:
            status = "rejected"
        else:
            # Check again with the order as it is now. It may have changed since the agent
            # asked: another refund went through, or the parcel was delivered. Ownership was
            # checked when the agent asked, and an order never changes owner.
            store.lock_order(conn, action.order_id)
            order = store.get_order(conn, action.order_id)
            email = order.customer_email if order else ""
            decision = check_action(order, email, action.action_type, action.args, settings)
            if decision.verdict == "deny":
                status, rule = "blocked", decision.policy_rule
                reason = f"Approved, but no longer allowed: {decision.reason}"
            else:
                store.apply_action(conn, action.action_type.value, action.order_id, action.args)
                status = "approved_and_executed"

        store.decide_action(conn, approval_id, status, rule, reason, reviewer, note)
        store.add_audit(
            conn,
            action.ticket_id,
            f"approval_{status}",
            reviewer,
            {"action_id": approval_id, "policy_rule": rule, "reason": reason, "note": note},
        )
        return store.get_action(conn, approval_id)
