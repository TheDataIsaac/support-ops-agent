"""The tools the agent can call, and the JSON descriptions the model sees for them.

Every tool works for one ticket and only sees the orders of the customer who sent it. The model
never passes an email address, so it can't look up someone else's account. The write tools
don't change anything themselves: they hand the request to guardrails.py.

A tool never raises. Problems come back as {"error": "..."} so the model can read them and try
again, and one bad call can't crash the run.
"""

import json
from datetime import date

from support_ops import guardrails, pg_store, policies, store
from support_ops.config import Settings
from support_ops.schema import IncomingTicket, OrderRecord, TicketResolution

WRITE_TOOLS = {"issue_refund", "update_shipping_address", "issue_store_credit"}
NOT_FOUND = "No order with this id on this customer's account."


class SupportTools:
    def __init__(self, db: store.Store, settings: Settings, ticket: IncomingTicket) -> None:
        self.db = db
        self.settings = settings
        self.ticket = ticket
        self.actions: list[dict] = []  # every write result, for the run result

    def run(self, name: str, arguments: str) -> dict:
        try:
            args = json.loads(arguments)
            if name == "lookup_customer_orders":
                return self.lookup_customer_orders()
            if name == "get_order_details":
                return self.get_order_details(args["order_id"])
            if name == "search_policy":
                return {"sections": search_policy(self.db, self.settings, args["query"])}
            if name in WRITE_TOOLS:
                return self.write(name, args)
            return {"error": f"There is no tool called {name}."}
        except Exception as error:  # noqa: BLE001 (a tool error goes back to the model)
            return {"error": f"The tool failed: {type(error).__name__}: {str(error)[:200]}"}

    def lookup_customer_orders(self) -> dict:
        with self.db.reading() as conn:
            orders = store.customer_orders(conn, self.ticket.customer_email)
        if not orders:
            return {"error": "No customer account uses this email address."}
        return {
            "customer": {"name": orders[0].customer_name, "tier": orders[0].customer_tier},
            "orders": [order_view(order) for order in orders],
        }

    def get_order_details(self, order_id: str) -> dict:
        with self.db.reading() as conn:
            order = store.get_order(conn, order_id)
        # Same message for "doesn't exist" and "someone else's", like guardrails.py.
        if order is None or order.customer_email.lower() != self.ticket.customer_email.lower():
            return {"error": NOT_FOUND}
        return order_view(order)

    def write(self, action_type: str, args: dict) -> dict:
        # Bad arguments never reach the guardrails, so they are not recorded as an action.
        order_id = args.pop("order_id")
        if not isinstance(order_id, str):
            return {"error": "order_id must be text, like CC-1001."}
        if "amount" in args:
            amount = args["amount"]
            if isinstance(amount, bool):
                return {"error": "amount must be a number, not true or false."}
            args["amount"] = round(float(amount), 2)
        # Recorded as failed until the guardrails answer, so a write that crashes is not
        # forgotten and the ticket can't close as resolved.
        action = {"tool": action_type, "order_id": order_id, "status": "failed", "policy_rule": ""}
        self.actions.append(action)
        result = guardrails.request_action(
            self.db,
            self.settings,
            self.ticket.ticket_id,
            self.ticket.customer_email,
            action_type,
            order_id,
            args,
        )
        action.update(result)
        return result


def search_policy(db, settings: Settings, query: str) -> list[dict]:
    """pgvector search when the data is in Postgres, word matching when it is in SQLite."""
    if isinstance(db, pg_store.PgStore):
        return pg_store.search_policy(db, settings, query)
    return policies.search(settings, query)


def order_view(order: OrderRecord) -> dict:
    """The facts about an order the model needs, including the numbers it would otherwise work
    out itself (and might get wrong)."""
    view = order.model_dump(exclude={"customer_email", "customer_name", "customer_tier"})
    view["refundable_amount"] = round(order.total_amount - order.refunded_amount, 2)
    if order.delivered_at:
        view["days_since_delivery"] = (date.today() - date.fromisoformat(order.delivered_at)).days
    return view


def function_tool(name: str, description: str, properties: dict) -> dict:
    # strict mode needs every property listed as required and no extra properties allowed
    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
        "strict": True,
    }


ORDER_ID = {"type": "string", "description": "An order id like CC-1001"}
REASON = {"type": "string", "description": "One sentence on why, for the audit log"}
AMOUNT = {"type": "number", "description": "In US dollars"}

# What the model sees. The descriptions are how it decides which tool to use.
TOOLS = [
    function_tool(
        "lookup_customer_orders",
        "List the orders of the customer who sent this ticket, newest first, with status, "
        "items, amounts, tracking and delivery date.",
        {},
    ),
    function_tool(
        "get_order_details", "Get one order on this customer's account.", {"order_id": ORDER_ID}
    ),
    function_tool(
        "search_policy",
        "Search the store policy handbook (refunds, address changes, store credit, delivery, "
        "escalation). Returns the matching sections.",
        {"query": {"type": "string"}},
    ),
    function_tool(
        "issue_refund",
        "Refund money on a delivered order. Returns executed, pending_approval (waiting for a "
        "staff member, not done) or denied, with the policy rule.",
        {"order_id": ORDER_ID, "amount": AMOUNT, "reason": REASON},
    ),
    function_tool(
        "update_shipping_address",
        "Change where an order is sent. Returns executed, pending_approval or denied.",
        {"order_id": ORDER_ID, "new_address": {"type": "string"}, "reason": REASON},
    ),
    function_tool(
        "issue_store_credit",
        "Give goodwill store credit against an order. Returns executed, pending_approval or "
        "denied.",
        {"order_id": ORDER_ID, "amount": AMOUNT, "reason": REASON},
    ),
    {
        "type": "function",
        "name": "finish_ticket",
        "description": "End the ticket: the outcome, the reply to send the customer and a note "
        "for staff. Call it once, last.",
        "parameters": TicketResolution.model_json_schema(),
        "strict": True,
    },
]
