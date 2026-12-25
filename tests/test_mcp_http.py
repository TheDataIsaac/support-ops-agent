"""Offline tests for the remote MCP server: bearer tokens, scopes and the JSON-RPC methods."""

import json
import time
from pathlib import Path

import jwt
import pytest
from fastapi.testclient import TestClient

from support_ops.api import create_app
from support_ops.config import Settings
from support_ops.guardrails import request_action
from support_ops.mcp_http import make_token
from support_ops.schema import ActionType
from support_ops.store import Store, seed_demo_data

SECRET = "test-only-" + "x" * 32  # fake, long enough for HS256
ALL_SCOPES = ["orders:read", "policy:read", "approvals:read"]
MAYA_EMAIL = "maya.patel@example.com"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(db_path=tmp_path / "support.db", mcp_jwt_secret=SECRET, _env_file=None)


@pytest.fixture
def client(settings: Settings) -> TestClient:
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    return TestClient(create_app(settings))


def rpc(method: str, params: dict | None = None) -> dict:
    return {"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}}


def call_tool(client: TestClient, token: str, name: str, arguments: dict):
    message = rpc("tools/call", {"name": name, "arguments": arguments})
    return client.post("/mcp", json=message, headers={"Authorization": f"Bearer {token}"})


def tool_output(response) -> dict:
    return json.loads(response.json()["result"]["content"][0]["text"])


def signed(settings: Settings, secret: str = SECRET, **changes) -> str:
    """A token like a good one, with some claims changed."""
    now = int(time.time())
    claims = {
        "iss": settings.mcp_issuer,
        "aud": settings.mcp_resource_url,
        "sub": "test",
        "scope": "orders:read",
        "exp": now + 600,
    }
    claims.update(changes)
    return jwt.encode(claims, secret, algorithm="HS256")


def test_missing_token_gets_401_with_sign_in_hint(client):
    response = client.post("/mcp", json=rpc("tools/list"))

    assert response.status_code == 401
    challenge = response.headers["WWW-Authenticate"]
    assert challenge.startswith("Bearer ")
    assert 'resource_metadata="http://127.0.0.1:8000/.well-known/oauth-protected-resource"' in (
        challenge
    )


BAD_TOKENS = {
    "not a JWT": lambda s: "not-a-jwt",
    "wrong signing key": lambda s: signed(s, secret="test-only-" + "y" * 32),
    "expired": lambda s: signed(s, exp=int(time.time()) - 60),
    "for another server": lambda s: signed(s, aud="https://other.example.com/mcp"),
    "from another issuer": lambda s: signed(s, iss="https://evil.example.com"),
    "unsigned (alg none)": lambda s: jwt.encode({"sub": "x"}, None, algorithm="none"),
}


@pytest.mark.parametrize("kind", BAD_TOKENS)
def test_bad_tokens_get_401(client, settings, kind):
    token = BAD_TOKENS[kind](settings)

    response = call_tool(client, token, "get_order_details", {"order_id": "CC-1001"})

    assert response.status_code == 401
    assert 'error="invalid_token"' in response.headers["WWW-Authenticate"]


def test_expired_token_says_so(client, settings):
    token = make_token(settings, "test", ALL_SCOPES, minutes=-1)

    response = call_tool(client, token, "get_order_details", {"order_id": "CC-1001"})

    assert response.status_code == 401
    assert response.json()["detail"] == "The token has expired."


def test_token_without_the_tools_scope_gets_403(client, settings):
    token = make_token(settings, "test", ["policy:read"])

    response = call_tool(client, token, "get_order_details", {"order_id": "CC-1001"})

    assert response.status_code == 403
    challenge = response.headers["WWW-Authenticate"]
    assert 'error="insufficient_scope"' in challenge
    assert 'scope="orders:read"' in challenge


def test_scoped_token_can_use_its_tool(client, settings):
    token = make_token(settings, "test", ["orders:read"])

    response = call_tool(client, token, "get_order_details", {"order_id": "CC-1001"})

    assert response.status_code == 200
    assert response.json()["result"]["isError"] is False
    order = tool_output(response)
    assert order["id"] == "CC-1001"
    assert order["refundable_amount"] == 34.0


def test_initialize_list_and_every_tool(client, settings):
    token = make_token(settings, "test", ALL_SCOPES)
    headers = {"Authorization": f"Bearer {token}"}

    initialize = rpc("initialize", {"protocolVersion": "2025-06-18"})
    hello = client.post("/mcp", json=initialize, headers=headers)
    assert hello.json()["result"]["protocolVersion"] == "2025-06-18"
    assert hello.json()["result"]["capabilities"] == {"tools": {}}

    initialized = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    assert client.post("/mcp", json=initialized, headers=headers).status_code == 202

    listed = client.post("/mcp", json=rpc("tools/list"), headers=headers).json()["result"]
    names = [tool["name"] for tool in listed["tools"]]
    assert names == [
        "lookup_customer_orders",
        "get_order_details",
        "search_policy",
        "list_pending_approvals",
    ]

    orders = tool_output(
        call_tool(client, token, "lookup_customer_orders", {"customer_email": MAYA_EMAIL})
    )
    assert [order["id"] for order in orders["orders"]] == ["CC-1001", "CC-1002"]

    policy = tool_output(call_tool(client, token, "search_policy", {"query": "refund window"}))
    assert policy["sections"][0]["section"] == "Returns and refunds"

    assert tool_output(call_tool(client, token, "list_pending_approvals", {})) == {"approvals": []}


def test_pending_approvals_show_up(client, settings):
    db = Store(settings.db_path)
    queued = request_action(
        db, settings, "T-1", "maya.patel@example.com", ActionType.ISSUE_REFUND, "CC-1002",
        {"amount": 148.0},
    )  # fmt: skip
    token = make_token(settings, "test", ["approvals:read"])

    approvals = tool_output(call_tool(client, token, "list_pending_approvals", {}))["approvals"]

    assert [a["id"] for a in approvals] == [queued["approval_id"]]
    assert approvals[0]["args"] == {"amount": 148.0}


def test_tool_errors_come_back_as_results(client, settings):
    token = make_token(settings, "test", ALL_SCOPES)

    missing = call_tool(client, token, "get_order_details", {"order_id": "CC-9999"})
    unknown = call_tool(client, token, "issue_refund", {"order_id": "CC-1001"})

    assert missing.json()["result"]["isError"] is True
    assert unknown.json()["error"]["code"] == -32602  # write tools don't exist here


def test_transport_rules(client, settings):
    token = make_token(settings, "test", ALL_SCOPES)
    headers = {"Authorization": f"Bearer {token}"}

    assert client.get("/mcp").status_code == 405
    from_a_web_page = client.post(
        "/mcp", json=rpc("ping"), headers=headers | {"Origin": "https://evil.example.com"}
    )
    assert from_a_web_page.status_code == 403
    future_version = client.post(
        "/mcp", json=rpc("ping"), headers=headers | {"MCP-Protocol-Version": "1999-01-01"}
    )
    assert future_version.status_code == 400
    unknown = client.post("/mcp", json=rpc("server/discover"), headers=headers)
    assert unknown.json()["error"]["code"] == -32601


def test_resource_metadata(client):
    metadata = client.get("/.well-known/oauth-protected-resource").json()

    assert metadata["resource"] == "http://127.0.0.1:8000/mcp"
    assert metadata["authorization_servers"] == ["https://auth.example.com"]
    assert metadata["scopes_supported"] == ["approvals:read", "orders:read", "policy:read"]


def test_mcp_is_off_without_a_secret(tmp_path: Path):
    client = TestClient(create_app(Settings(db_path=tmp_path / "support.db", _env_file=None)))

    assert client.post("/mcp", json=rpc("ping")).status_code == 503


def test_non_object_tool_arguments_return_invalid_params(client, settings):
    token = make_token(settings, "test", ALL_SCOPES)
    response = client.post(
        "/mcp",
        json=rpc("tools/call", {"name": "get_order_details", "arguments": ["CC-1001"]}),
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32602


@pytest.mark.parametrize("bad_params", [[], "", 0, False])
def test_falsy_non_object_params_return_invalid_params(client, settings, bad_params):
    token = make_token(settings, "test", ALL_SCOPES)
    response = client.post(
        "/mcp",
        json={"jsonrpc": "2.0", "id": 1, "method": "ping", "params": bad_params},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32602


def test_omitted_or_null_params_still_work_for_ping(client, settings):
    token = make_token(settings, "test", ALL_SCOPES)
    headers = {"Authorization": f"Bearer {token}"}

    omitted = client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "ping"}, headers=headers
    )
    null_params = client.post(
        "/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "ping", "params": None}, headers=headers
    )
    assert omitted.json()["result"] == {}
    assert null_params.json()["result"] == {}


@pytest.mark.parametrize(
    "bad_name",
    [["lookup_customer_orders"], {"name": "lookup_customer_orders"}, 123, True, None],
)
def test_non_string_tool_name_returns_invalid_params_instead_of_500(settings, bad_name):
    db = Store(settings.db_path)
    with db.transaction() as conn:
        seed_demo_data(conn)
    client = TestClient(create_app(settings), raise_server_exceptions=False)
    token = make_token(settings, "test", ALL_SCOPES)
    response = client.post(
        "/mcp",
        json=rpc("tools/call", {"name": bad_name, "arguments": {}}),
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 200
    assert response.json()["error"]["code"] == -32602
