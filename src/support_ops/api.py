"""The web service: the help desk webhook, the approval queue, orders and the audit log, plus
the remote MCP server (mcp_http.py) and the Slack approval buttons (slack.py).

Start it with `support serve`. FastAPI shows every endpoint at /docs.
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from support_ops import store
from support_ops.agent import handle_ticket
from support_ops.config import Settings
from support_ops.guardrails import AlreadyDecided, ApprovalNotFound, decide_approval
from support_ops.mcp_http import add_mcp_routes
from support_ops.schema import ApprovalRecord, AuditEntry, IncomingTicket, OrderRecord, RunResult
from support_ops.slack import add_slack_routes


class Review(BaseModel):
    reviewer: str
    note: str = ""


def create_app(settings: Settings) -> FastAPI:
    db = store.open_store(settings)
    app = FastAPI(title="Cedar & Clay support ops")

    # Plain `def` endpoints: FastAPI runs each one in a worker thread, and each opens its own
    # database connection.

    @app.post("/webhooks/ticket")
    def receive_ticket(ticket: IncomingTicket) -> RunResult:
        return handle_ticket(ticket, settings, db)

    @app.get("/approvals")
    def pending_approvals() -> list[ApprovalRecord]:
        with db.reading() as conn:
            return store.list_actions(conn, status="pending_approval")

    @app.post("/approvals/{approval_id}/approve")
    def approve(approval_id: str, review: Review) -> ApprovalRecord:
        return decide(approval_id, True, review)

    @app.post("/approvals/{approval_id}/reject")
    def reject(approval_id: str, review: Review) -> ApprovalRecord:
        return decide(approval_id, False, review)

    def decide(approval_id: str, approve: bool, review: Review) -> ApprovalRecord:
        try:
            return decide_approval(db, settings, approval_id, approve, review.reviewer, review.note)
        except ApprovalNotFound as error:
            raise HTTPException(status_code=404, detail=str(error))
        except AlreadyDecided as error:
            raise HTTPException(status_code=409, detail=str(error))

    @app.get("/orders/{order_id}")
    def get_order(order_id: str) -> OrderRecord:
        with db.reading() as conn:
            order = store.get_order(conn, order_id)
        if order is None:
            raise HTTPException(status_code=404, detail=f"No order {order_id}.")
        return order

    @app.get("/audit/{ticket_id}")
    def audit(ticket_id: str) -> list[AuditEntry]:
        with db.reading() as conn:
            return store.audit_for(conn, ticket_id)

    add_mcp_routes(app, settings, db)
    add_slack_routes(app, settings, db)
    return app
