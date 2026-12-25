"""The web service: the help desk webhook, the approval queue, orders and the audit log, plus
the remote MCP server (mcp_http.py) and the Slack approval buttons (slack.py).

Start it with `support serve`. FastAPI shows every endpoint at /docs.
"""

import hmac
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, StringConstraints

from support_ops import agent, store
from support_ops.agent import handle_ticket
from support_ops.config import Settings
from support_ops.guardrails import AlreadyDecided, ApprovalNotFound, decide_approval
from support_ops.mcp_http import add_mcp_routes
from support_ops.schema import ApprovalRecord, AuditEntry, IncomingTicket, OrderRecord, RunResult
from support_ops.slack import add_slack_routes


class Review(BaseModel):
    # Spaces are trimmed and an empty name is refused, so every decision names who made it.
    reviewer: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    note: str = ""


def create_app(settings: Settings) -> FastAPI:
    db = store.open_store(settings)
    cached_client: tuple[object, object] | None = None

    def get_openai_client():
        nonlocal cached_client
        if not settings.openai_api_key:
            return None
        factory = agent.OpenAI
        if cached_client is None or cached_client[0] is not factory:
            cached_client = (factory, factory(api_key=settings.openai_api_key, timeout=120))
        return cached_client[1]

    app = FastAPI(title="Cedar & Clay support ops")

    def require_staff(x_api_key: Annotated[str | None, Header()] = None) -> None:
        """Let a request through only with the staff key. Off (503) until STAFF_API_KEY is set,
        like the MCP and Slack routes, so a new install never exposes orders by default."""
        if not settings.staff_api_key:
            raise HTTPException(503, "The staff routes are off. Set STAFF_API_KEY to turn them on.")
        # compare_digest takes the same time however much matches; bytes also accept any text.
        if x_api_key is None or not hmac.compare_digest(
            x_api_key.encode(), settings.staff_api_key.encode()
        ):
            raise HTTPException(401, "Send the staff key in the X-API-Key header.")

    staff = [Depends(require_staff)]

    # Plain `def` endpoints: FastAPI runs each one in a worker thread, and each opens its own
    # database connection.

    @app.post("/webhooks/ticket")
    def receive_ticket(ticket: IncomingTicket) -> RunResult:
        return handle_ticket(ticket, settings, db, client=get_openai_client())

    @app.get("/approvals", dependencies=staff)
    def pending_approvals() -> list[ApprovalRecord]:
        with db.reading() as conn:
            return store.list_actions(conn, status="pending_approval")

    @app.post("/approvals/{approval_id}/approve", dependencies=staff)
    def approve(approval_id: str, review: Review) -> ApprovalRecord:
        return decide(approval_id, True, review)

    @app.post("/approvals/{approval_id}/reject", dependencies=staff)
    def reject(approval_id: str, review: Review) -> ApprovalRecord:
        return decide(approval_id, False, review)

    def decide(approval_id: str, approve: bool, review: Review) -> ApprovalRecord:
        try:
            return decide_approval(db, settings, approval_id, approve, review.reviewer, review.note)
        except ApprovalNotFound as error:
            raise HTTPException(status_code=404, detail=str(error))
        except AlreadyDecided as error:
            raise HTTPException(status_code=409, detail=str(error))

    @app.get("/orders/{order_id}", dependencies=staff)
    def get_order(order_id: str) -> OrderRecord:
        with db.reading() as conn:
            order = store.get_order(conn, order_id)
        if order is None:
            raise HTTPException(status_code=404, detail=f"No order {order_id}.")
        return order

    @app.get("/audit/{ticket_id}", dependencies=staff)
    def audit(ticket_id: str) -> list[AuditEntry]:
        with db.reading() as conn:
            return store.audit_for(conn, ticket_id)

    add_mcp_routes(app, settings, db)
    add_slack_routes(app, settings, db)
    return app
