"""The store policy handbook, which the agent reads with the search_policy tool.

The handbook is for the model: it explains the rules so the agent can decide what to ask for and
explain decisions to customers. It enforces nothing. guardrails.py enforces the same rules in
code, and the numbers here come from the same settings, so the two always agree. The ids in
brackets are the policy_rule names guardrails.py returns.
"""

from support_ops.config import Settings
from support_ops.guardrails import MAX_STORE_CREDIT


def handbook(settings: Settings) -> dict[str, str]:
    refund_limit = f"${settings.auto_refund_limit:.0f}"
    credit_limit = f"${settings.auto_credit_limit:.0f}"
    window = settings.return_window_days
    return {
        "Returns and refunds": (
            f"Delivered orders can be refunded within {window} days of delivery "
            "[refund.return_window]. A refund can cover part or all of an order, but never more "
            "than what is left to refund, which is the total minus earlier refunds "
            "[refund.over_balance]. Final-sale items can't be returned or refunded "
            "[refund.final_sale]. Orders that haven't been delivered can't be refunded yet "
            f"[refund.not_delivered]. Refunds under {refund_limit} are issued straight away "
            f"[refund.auto]. Refunds of {refund_limit} or more wait for a manager to approve "
            "them [refund.needs_approval]. Earlier refunds on the same order count towards that "
            "limit. Refund the amount the customer asks for, up to the order total; don't add "
            "extra."
        ),
        "Shipping address changes": (
            "While an order is processing, the address can be changed straight away "
            "[address.processing]. Once it has shipped, the carrier has to reroute the parcel, so "
            "a staff member must approve the change [address.shipped]. Delivered and cancelled "
            "orders can't be changed [address.too_late]."
        ),
        "Store credit": (
            "Store credit is a goodwill gesture for a late delivery, a small flaw the customer is "
            "happy to keep, or a similar letdown. Give the amount the customer asks for, up to "
            f"${MAX_STORE_CREDIT:.0f}, once per order [credit.amount] [credit.already_issued]. "
            "Cancelled orders [credit.cancelled] and orders that have already been fully refunded "
            "[credit.already_refunded] can't get store credit. "
            f"Up to {credit_limit} is added straight away [credit.auto]; more waits for a "
            "manager [credit.needs_approval]. Only give store credit when the customer asks for "
            "it or for something to make up for a problem. It doesn't replace a refund they are "
            "owed."
        ),
        "Order status and delivery": (
            "Processing orders usually ship within 2 working days. Shipped orders arrive in 3 to "
            "5 working days; give the customer the tracking number. Customers can only be helped "
            "with orders on their own account [ownership]."
        ),
        "Escalation": (
            "Hand the ticket to a person, and change nothing, when the customer: mentions a "
            "chargeback or a dispute with their bank or card company; threatens legal action or "
            "mentions a lawyer; is a VIP customer disputing a charge or a decision; or reports an "
            "injury or a safety problem with a product. Tell them a senior team member will reply "
            "within one working day."
        ),
    }


def search(settings: Settings, query: str) -> list[dict]:
    """Sections that share the most words with the query. Every section if nothing matches."""
    words = [word for word in query.lower().split() if len(word) > 2]
    scored = []
    for title, text in handbook(settings).items():
        score = sum(word in (title + " " + text).lower() for word in words)
        scored.append((score, title, text))
    scored.sort(key=lambda item: item[0], reverse=True)
    matches = [item for item in scored if item[0] > 0][:3] or scored
    return [{"section": title, "text": text} for _, title, text in matches]
