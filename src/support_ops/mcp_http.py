"""A remote MCP server, so an MCP client (Claude, an IDE, another agent) can read support data
over HTTP, signed in with an OAuth access token.

It uses MCP's Streamable HTTP transport in its simplest form: the client POSTs one JSON-RPC
message to /mcp and gets one JSON answer back. There are no sessions and no event streams,
because every tool here is a quick read. The four tools only read; nothing here can change an
order.

Every request needs `Authorization: Bearer <token>`. The token is a JWT that the OAuth server
(settings.mcp_issuer) signed for this server (settings.mcp_resource_url), and each tool needs
one scope in it:

    lookup_customer_orders, get_order_details  ->  orders:read
    search_policy                               ->  policy:read
    list_pending_approvals                      ->  approvals:read

No token, or a bad or expired one, gets 401. A good token without the tool's scope gets 403.
"""

import json
import time
from typing import Annotated, Any
from urllib.parse import urlsplit

import jwt
from fastapi import Body, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, Response

from support_ops import store
from support_ops.config import Settings
from support_ops.tools import order_view, search_policy

# The handshake-era protocol versions this server speaks, newest first.
SUPPORTED_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26"]

SCOPE_FOR_TOOL = {
    "lookup_customer_orders": "orders:read",
    "get_order_details": "orders:read",
    "search_policy": "policy:read",
    "list_pending_approvals": "approvals:read",
}


def tool(name: str, description: str, properties: dict) -> dict:
    return {
        "name": name,
        "description": description,
        "inputSchema": {"type": "object", "properties": properties, "required": list(properties)},
        "annotations": {"readOnlyHint": True},
    }


TOOLS = [
    tool(
        "lookup_customer_orders",
        "List a customer's orders, newest first, by their email address.",
        {"customer_email": {"type": "string"}},
    ),
    tool(
        "get_order_details",
        "Get one order by id, like CC-1001.",
        {"order_id": {"type": "string"}},
    ),
    tool(
        "search_policy",
        "Search the store policy handbook. Returns the closest sections.",
        {"query": {"type": "string"}},
    ),
    tool("list_pending_approvals", "List the actions waiting for a person to approve.", {}),
]


# Tokens


def make_token(settings: Settings, subject: str, scopes: list[str], minutes: int = 60) -> str:
    """Sign an access token the way the OAuth server would. Used by `support mcp-token` and the
    tests; in real use the OAuth server issues tokens and this server only checks them."""
    issued = int(time.time())
    claims = {
        "iss": settings.mcp_issuer,
        "aud": settings.mcp_resource_url,
        "sub": subject,
        "scope": " ".join(scopes),
        "iat": issued,
        "exp": issued + minutes * 60,
    }
    return jwt.encode(claims, settings.mcp_jwt_secret, algorithm="HS256")


def metadata_url(settings: Settings) -> str:
    parts = urlsplit(settings.mcp_resource_url)
    return f"{parts.scheme}://{parts.netloc}/.well-known/oauth-protected-resource"


def challenge(settings: Settings, **params: str) -> str:
    """The WWW-Authenticate header: it tells the client where to find out how to sign in."""
    fields = [f'{key}="{value}"' for key, value in params.items()]
    fields.append(f'resource_metadata="{metadata_url(settings)}"')
    return "Bearer " + ", ".join(fields)


def unauthorized(settings: Settings, detail: str, **params: str) -> HTTPException:
    headers = {"WWW-Authenticate": challenge(settings, **params)}
    return HTTPException(status_code=401, detail=detail, headers=headers)


def verify_token(authorization: str | None, settings: Settings) -> dict:
    """Return the token's claims, or raise a 401."""
    if not authorization or not authorization.startswith("Bearer "):
        raise unauthorized(settings, "Send an access token: Authorization: Bearer <token>.")
    token = authorization.removeprefix("Bearer ").strip()
    try:
        return jwt.decode(
            token,
            settings.mcp_jwt_secret,
            algorithms=["HS256"],  # only this one, so a token can't choose a weaker algorithm
            audience=settings.mcp_resource_url,  # made for this server, not for another one
            issuer=settings.mcp_issuer,
            options={"require": ["exp", "iss", "aud", "sub"]},
        )
    except jwt.ExpiredSignatureError:
        raise unauthorized(settings, "The token has expired.", error="invalid_token")
    except jwt.InvalidTokenError as error:
        raise unauthorized(settings, f"The token isn't valid: {error}", error="invalid_token")


def require_scope(claims: dict, scope: str, settings: Settings) -> None:
    """Raise a 403 unless the token was granted this scope."""
    granted = claims.get("scope", "")
    granted = granted.split() if isinstance(granted, str) else []
    if scope not in granted:
        headers = {"WWW-Authenticate": challenge(settings, error="insufficient_scope", scope=scope)}
        raise HTTPException(status_code=403, detail=f"This tool needs {scope}.", headers=headers)


# Tools


def run_tool(db, settings: Settings, name: str, args: dict) -> dict:
    """Run one read-only tool. Problems come back as {"error": ...} instead of crashing."""
    try:
        if name == "lookup_customer_orders":
            with db.reading() as conn:
                orders = store.customer_orders(conn, args["customer_email"])
            return {"orders": [order_view(order) for order in orders]}
        if name == "get_order_details":
            with db.reading() as conn:
                order = store.get_order(conn, args["order_id"])
            return order_view(order) if order else {"error": f"No order {args['order_id']}."}
        if name == "search_policy":
            return {"sections": search_policy(db, settings, args["query"])}
        if name == "list_pending_approvals":
            with db.reading() as conn:
                waiting = store.list_actions(conn, status="pending_approval")
            return {"approvals": [action.model_dump(mode="json") for action in waiting]}
        return {"error": f"There is no tool called {name}."}
    except Exception as error:  # noqa: BLE001 (a tool error goes back to the client)
        return {"error": f"{type(error).__name__}: {str(error)[:200]}"}


# JSON-RPC answers


def result(request_id, value: dict) -> JSONResponse:
    return JSONResponse({"jsonrpc": "2.0", "id": request_id, "result": value})


def rpc_error(request_id, code: int, message: str, status: int = 200) -> JSONResponse:
    body = {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}
    return JSONResponse(body, status_code=status)


def add_mcp_routes(app: FastAPI, settings: Settings, db) -> None:
    @app.get("/.well-known/oauth-protected-resource")
    def resource_metadata() -> dict:
        """RFC 9728: which OAuth server issues tokens for this server, and which scopes exist."""
        return {
            "resource": settings.mcp_resource_url,
            "authorization_servers": [settings.mcp_issuer],
            "scopes_supported": sorted(set(SCOPE_FOR_TOOL.values())),
            "bearer_methods_supported": ["header"],
        }

    @app.get("/mcp")
    def no_event_stream() -> Response:
        # A client may ask for a stream of messages the server starts. This server never
        # starts any, and the transport says to answer 405.
        return Response(status_code=405, headers={"Allow": "POST"})

    @app.post("/mcp")
    def mcp(
        message: Annotated[Any, Body()],
        authorization: Annotated[str | None, Header()] = None,
        origin: Annotated[str | None, Header()] = None,
        mcp_protocol_version: Annotated[str | None, Header()] = None,
    ) -> Response:
        if not settings.mcp_jwt_secret:
            raise HTTPException(status_code=503, detail="Set MCP_JWT_SECRET to turn on /mcp.")
        # Browsers send an Origin header; MCP clients in a terminal or on a server don't. No
        # web page should call this server, so refusing any Origin blocks DNS rebinding, where
        # a page tricks the browser into calling a server on the visitor's own machine.
        if origin is not None:
            raise HTTPException(status_code=403, detail="Requests from web pages are refused.")
        claims = verify_token(authorization, settings)
        if mcp_protocol_version and mcp_protocol_version not in SUPPORTED_VERSIONS:
            problem = f"Unsupported protocol version {mcp_protocol_version}."
            return rpc_error(None, -32600, problem, status=400)
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0":
            return rpc_error(None, -32600, "Send one JSON-RPC 2.0 message.", status=400)
        if "id" not in message:
            # A notification, such as notifications/initialized. Nothing to answer.
            return Response(status_code=202)

        request_id = message["id"]
        method = message.get("method")
        params = {} if message.get("params") is None else message["params"]
        if not isinstance(params, dict):
            return rpc_error(request_id, -32602, "params must be a JSON object.")

        if method == "initialize":
            asked = params.get("protocolVersion")
            version = asked if asked in SUPPORTED_VERSIONS else SUPPORTED_VERSIONS[0]
            return result(
                request_id,
                {
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "cedar-clay-support", "version": "0.1.0"},
                },
            )
        if method == "ping":
            return result(request_id, {})
        if method == "tools/list":
            return result(request_id, {"tools": TOOLS})
        if method == "tools/call":
            name = params.get("name")
            if not isinstance(name, str) or name not in SCOPE_FOR_TOOL:
                return rpc_error(request_id, -32602, f"Unknown tool: {name}")
            arguments = params.get("arguments")
            if arguments is not None and not isinstance(arguments, dict):
                return rpc_error(request_id, -32602, "arguments must be a JSON object.")
            require_scope(claims, SCOPE_FOR_TOOL[name], settings)
            output = run_tool(db, settings, name, arguments or {})
            content = [{"type": "text", "text": json.dumps(output)}]
            return result(request_id, {"content": content, "isError": "error" in output})
        return rpc_error(request_id, -32601, f"Method not found: {method}")
