"""Slack approval buttons. A reviewer clicks Approve or Reject on a Slack message, and Slack
POSTs the click to /webhooks/slack/interactions.

Anyone on the internet can POST to that URL, so every request is checked before it is read:

1. The signature. Slack signs "v0:<timestamp>:<raw body>" with HMAC-SHA256, keyed with the
   app's signing secret, and sends the result in X-Slack-Signature. This code works out the
   same value and compares. A changed body or a wrong secret gives a different value.
2. The time. A signed request copied off the network would pass step 1 forever, so a request
   more than five minutes away from now is refused.

Then the click becomes the same decide_approval call the API and the CLI make. A second click,
or Slack delivering the same click twice, finds the action already decided and changes nothing.
"""

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from urllib.parse import parse_qs

from fastapi import FastAPI, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from support_ops import store
from support_ops.config import Settings
from support_ops.guardrails import AlreadyDecided, ApprovalNotFound, decide_approval

MAX_AGE_SECONDS = 5 * 60


class BadSignature(Exception):
    pass


@dataclass
class Click:
    approval_id: str
    approve: bool
    reviewer: str


def verify_signature(secret: str, timestamp: str, body: bytes, signature: str) -> None:
    """Raise BadSignature unless Slack signed this exact body within the last five minutes."""
    try:
        sent_at = int(timestamp)
    except ValueError:
        raise BadSignature("The timestamp isn't a number.")
    # Whole numbers only: a timestamp hundreds of digits long doesn't fit in a float.
    if abs(int(time.time()) - sent_at) > MAX_AGE_SECONDS:
        raise BadSignature("The request is more than five minutes old.")
    signed = b"v0:" + timestamp.encode() + b":" + body
    expected = "v0=" + hmac.new(secret.encode(), signed, hashlib.sha256).hexdigest()
    # compare_digest takes as long when the first character differs as when the last one does,
    # so an attacker can't time the replies to guess the signature one character at a time.
    # Compared as bytes, because with text it raises an error on any letter outside ASCII.
    if not hmac.compare_digest(expected.encode(), signature.encode()):
        raise BadSignature("The signature doesn't match.")


def read_click(body: bytes) -> Click:
    """Slack sends a click as a form with one field, payload, which holds JSON."""
    form = parse_qs(body.decode())
    payload = json.loads(form["payload"][0])
    if payload.get("type") != "block_actions":
        raise ValueError(f"Not a button click: {payload.get('type')}")
    action = payload["actions"][0]
    if action["action_id"] not in ("approve", "reject"):
        raise ValueError(f"Unknown button: {action['action_id']}")
    approval_id = action["value"]  # the button was built with the approval id as its value
    if not isinstance(approval_id, str) or not approval_id.strip():
        raise ValueError("Button value must be a non-empty string.")
    user = payload["user"]
    return Click(
        approval_id=approval_id,
        approve=action["action_id"] == "approve",
        reviewer="slack:" + (user.get("username") or user["id"]),
    )


def add_slack_routes(app: FastAPI, settings: Settings, db) -> None:
    @app.post("/webhooks/slack/interactions")
    async def slack_click(request: Request) -> dict:
        if not settings.slack_signing_secret:
            raise HTTPException(status_code=503, detail="Set SLACK_SIGNING_SECRET to turn this on.")
        # The raw bytes, exactly as sent. Parsing first and signing the parsed version again
        # could change a space or the key order, and the signature would never match.
        body = await request.body()
        timestamp = request.headers.get("X-Slack-Request-Timestamp", "")
        signature = request.headers.get("X-Slack-Signature", "")
        try:
            verify_signature(settings.slack_signing_secret, timestamp, body, signature)
        except BadSignature as error:
            raise HTTPException(status_code=401, detail=str(error))
        try:
            click = read_click(body)
        except (KeyError, IndexError, ValueError, TypeError, AttributeError) as error:
            raise HTTPException(status_code=400, detail=f"Can't read this click: {error}")

        def read_existing(approval_id: str):
            with db.reading() as conn:
                return store.get_action(conn, approval_id)

        # decide_approval waits on the database, so it runs in a worker thread instead of
        # holding up the server's event loop.
        try:
            action = await run_in_threadpool(
                decide_approval, db, settings, click.approval_id, click.approve, click.reviewer,
                "Decided in Slack",
            )  # fmt: skip
        except ApprovalNotFound as error:
            raise HTTPException(status_code=404, detail=str(error))
        except AlreadyDecided:
            # A repeat: answer with how it was decided the first time, and change nothing.
            action = await run_in_threadpool(read_existing, click.approval_id)
            return {"approval_id": action.id, "status": action.status, "duplicate": True}
        return {"approval_id": action.id, "status": action.status, "duplicate": False}
