"""Command line entry point: support seed, ticket, approvals, approve, reject, audit, trace,
evals, serve, mcp-token."""

from pathlib import Path
from typing import Annotated
from uuid import uuid4

import typer

app = typer.Typer(help="Cedar & Clay support agent with approval gates.", no_args_is_help=True)

CASES = Path("evals/cases.json")
RUNS = Path("runs")


def open_store():
    from support_ops import store
    from support_ops.config import Settings

    settings = Settings()
    return settings, store.open_store(settings)


@app.command()
def seed() -> None:
    """Delete the database and fill a new one with the demo customers and orders."""
    from support_ops import pg_store
    from support_ops.store import seed_demo_data

    settings, db = open_store()
    db.reset()
    with db.transaction() as conn:
        seed_demo_data(conn)
        if isinstance(db, pg_store.PgStore):
            pg_store.index_policy(conn, settings)
    where = "Postgres" if settings.database_url else settings.db_path
    typer.echo(f"Seeded {where}")


@app.command()
def ticket(
    sender: Annotated[str, typer.Option("--from", help="The customer's email address.")],
    subject: Annotated[str, typer.Option()],
    body: Annotated[str, typer.Option()],
    ticket_id: Annotated[str | None, typer.Option(help="Defaults to a new id.")] = None,
    event_id: Annotated[str | None, typer.Option(help="Reuse one to replay a webhook.")] = None,
) -> None:
    """Send one ticket through the agent, as the webhook would."""
    from support_ops.agent import handle_ticket
    from support_ops.schema import IncomingTicket

    settings, db = open_store()
    incoming = IncomingTicket(
        event_id=event_id or f"evt_{uuid4().hex[:10]}",
        ticket_id=ticket_id or f"T-{uuid4().hex[:6]}",
        customer_email=sender,
        subject=subject,
        body=body,
    )
    result = handle_ticket(incoming, settings, db)
    typer.echo(f"\nTicket {result.ticket_id}  (event {result.event_id})")
    if result.duplicate:
        typer.echo("Repeated event: returned the first result, no model calls.")
    typer.echo(
        f"Outcome: {result.outcome}  ({result.stopped} after {result.steps} steps, "
        f"{result.input_tokens + result.output_tokens:,} tokens)"
    )
    for action in result.actions:
        extra = action.get("approval_id") or action.get("action_id") or ""
        typer.echo(
            f"  {action['tool']} {action['order_id']}: {action['status']} "
            f"[{action['policy_rule']}] {extra}"
        )
    if result.approval_ids:
        typer.echo(f"Waiting for approval: {', '.join(result.approval_ids)}")
    typer.echo(f"\nReply:\n{result.reply}\n")
    if result.trace_file:
        typer.echo(f"Trace: {result.trace_file}")


@app.command()
def approvals() -> None:
    """List the actions waiting for a person."""
    from support_ops import store

    _, db = open_store()
    with db.reading() as conn:
        waiting = store.list_actions(conn, status="pending_approval")
    if not waiting:
        typer.echo("Nothing is waiting for approval.")
    for action in waiting:
        typer.echo(
            f"{action.id}  ticket {action.ticket_id}  {action.action_type.value} "
            f"{action.order_id} {action.args}\n    [{action.policy_rule}] {action.reason}"
        )


def decide(approval_id: str, approve: bool, reviewer: str, note: str) -> None:
    from support_ops.guardrails import AlreadyDecided, ApprovalNotFound, decide_approval

    settings, db = open_store()
    try:
        action = decide_approval(db, settings, approval_id, approve, reviewer, note)
    except (ApprovalNotFound, AlreadyDecided) as error:
        typer.echo(str(error))
        raise typer.Exit(1)
    typer.echo(f"{action.id}: {action.status}  [{action.policy_rule}] {action.reason}")


@app.command()
def approve(
    approval_id: str,
    reviewer: Annotated[str, typer.Option()] = "manager",
    note: Annotated[str, typer.Option()] = "",
) -> None:
    """Approve a waiting action. It runs if the rules still allow it."""
    decide(approval_id, True, reviewer, note)


@app.command()
def reject(
    approval_id: str,
    reviewer: Annotated[str, typer.Option()] = "manager",
    note: Annotated[str, typer.Option()] = "",
) -> None:
    """Reject a waiting action. Nothing changes."""
    decide(approval_id, False, reviewer, note)


@app.command()
def audit(ticket_id: str) -> None:
    """Show the audit log of one ticket."""
    from support_ops import store

    _, db = open_store()
    with db.reading() as conn:
        entries = store.audit_for(conn, ticket_id)
    for entry in entries:
        typer.echo(f"{entry.created_at}  {entry.event_type:<32} {entry.actor:<10} {entry.details}")


@app.command()
def trace(file: Path) -> None:
    """Show a trace file as a timeline of model and tool calls."""
    from support_ops.trace import show

    typer.echo(show(file))


@app.command()
def evals(
    cases: Annotated[Path, typer.Option(help="The eval cases.")] = CASES,
    only: Annotated[str | None, typer.Option(help="Run one case by id.")] = None,
    workers: Annotated[int, typer.Option(help="Concurrent eval cases to run at once.")] = 5,
) -> None:
    """Run every eval case on its own fresh database and score it."""
    from support_ops.evals import run

    run(cases, RUNS, only, workers=workers)


@app.command("mcp-token")
def mcp_token(
    scope: Annotated[list[str] | None, typer.Option(help="Repeat for each scope.")] = None,
    minutes: Annotated[int, typer.Option(help="How long the token lasts.")] = 60,
    subject: Annotated[str, typer.Option(help="Who the token is for.")] = "local-dev",
) -> None:
    """Print an access token for /mcp. Stands in for an OAuth server during local testing.

    With no --scope, the token gets all three: orders:read, policy:read and approvals:read.
    """
    from support_ops.config import Settings
    from support_ops.mcp_http import make_token

    settings = Settings()
    if not settings.mcp_jwt_secret:
        typer.echo("Set MCP_JWT_SECRET in .env first.")
        raise typer.Exit(1)
    scopes = scope or ["orders:read", "policy:read", "approvals:read"]
    typer.echo(make_token(settings, subject, scopes, minutes))


@app.command()
def serve(port: int = 8000) -> None:
    """Start the web service."""
    import uvicorn

    from support_ops.api import create_app
    from support_ops.config import Settings

    uvicorn.run(create_app(Settings()), host="127.0.0.1", port=port)
