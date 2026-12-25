"""The SQLite database: customers, orders, webhook events, the approval queue and the audit log.

Plain sqlite3, no ORM. Every change happens inside BEGIN IMMEDIATE, which takes the write lock
before reading anything. Two requests can't both read the same balance and both act on it: the
second one waits until the first has committed, then reads the new balance.

The query functions below also run on Postgres (pg_store.py) without changes. The only places
the two databases differ are opening a connection and locking, which lock_order and lock_action
handle.
"""

import json
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from uuid import uuid4

from support_ops.config import Settings
from support_ops.schema import ApprovalRecord, AuditEntry, OrderRecord

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    email TEXT NOT NULL UNIQUE,
    name TEXT NOT NULL,
    tier TEXT NOT NULL CHECK (tier IN ('standard', 'vip'))
);
CREATE TABLE IF NOT EXISTS orders (
    id TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers (id),
    status TEXT NOT NULL CHECK (status IN ('processing', 'shipped', 'delivered', 'cancelled')),
    items TEXT NOT NULL,
    total_amount REAL NOT NULL,
    refunded_amount REAL NOT NULL DEFAULT 0,
    store_credit_issued REAL NOT NULL DEFAULT 0,
    final_sale INTEGER NOT NULL DEFAULT 0,
    shipping_address TEXT NOT NULL,
    tracking_number TEXT,
    delivered_at TEXT,
    created_at TEXT NOT NULL,
    -- a last line of defence: the database itself refuses to refund more than the total
    CHECK (refunded_amount <= total_amount)
);
CREATE TABLE IF NOT EXISTS webhook_events (
    event_id TEXT PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    status TEXT NOT NULL,  -- processing, completed or failed
    result_json TEXT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS actions (
    id TEXT PRIMARY KEY,
    idempotency_key TEXT UNIQUE,  -- NULL for blocked actions, so a corrected request can run
    ticket_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    action_type TEXT NOT NULL,
    args_json TEXT NOT NULL,
    status TEXT NOT NULL,
    policy_rule TEXT NOT NULL,
    reason TEXT NOT NULL,
    decided_by TEXT,
    decision_note TEXT,
    created_at TEXT NOT NULL,
    decided_at TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY,
    ticket_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

ORDER_QUERY = """
SELECT o.*, c.email AS customer_email, c.name AS customer_name, c.tier AS customer_tier
FROM orders o JOIN customers c ON c.id = o.customer_id
"""


def open_store(settings: Settings):
    """SQLite by default. Postgres when DATABASE_URL is a postgresql:// URL."""
    url = settings.database_url
    if not url:
        return Store(settings.db_path)
    if url.startswith(("postgresql://", "postgres://")):
        # Imported here, not at the top, because pg_store.py itself imports this module.
        from support_ops.pg_store import PgStore

        return PgStore(url)
    raise ValueError("DATABASE_URL must be empty (SQLite) or a postgresql:// URL.")


class Store:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.create_tables()

    def create_tables(self) -> None:
        conn = self.connect()
        conn.executescript(SCHEMA)
        conn.close()

    def reset(self) -> None:
        """Delete every row by deleting the database files, then create empty tables."""
        for suffix in ["", "-wal", "-shm"]:
            Path(f"{self.path}{suffix}").unlink(missing_ok=True)
        self.create_tables()

    def connect(self) -> sqlite3.Connection:
        # isolation_level=None stops sqlite3 from opening transactions on its own, so the
        # code decides exactly where each one starts and ends.
        conn = sqlite3.connect(self.path, timeout=10, isolation_level=None)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL")  # readers don't block the writer
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def transaction(self):
        """A connection holding the write lock. Commits at the end, or rolls back on an error."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        finally:
            conn.close()

    @contextmanager
    def reading(self):
        """A connection for reads only."""
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


# Orders


# Locks. SQLite's BEGIN IMMEDIATE already locked the whole database for this transaction, so on
# SQLite these do nothing. Postgres locks single rows instead: SELECT ... FOR UPDATE holds the
# row until the transaction ends, and a second transaction asking for the same row waits here
# until the first commits, then reads the new values.


def lock_order(conn, order_id: str) -> None:
    if not isinstance(conn, sqlite3.Connection):
        conn.execute("SELECT id FROM orders WHERE id = ? FOR UPDATE", (order_id,))


def lock_action(conn, action_id: str) -> None:
    if not isinstance(conn, sqlite3.Connection):
        conn.execute("SELECT id FROM actions WHERE id = ? FOR UPDATE", (action_id,))


def get_order(conn, order_id: str) -> OrderRecord | None:
    row = conn.execute(ORDER_QUERY + " WHERE o.id = ?", (order_id,)).fetchone()
    return OrderRecord(**dict(row)) if row else None


def customer_orders(conn, email: str) -> list[OrderRecord]:
    rows = conn.execute(
        ORDER_QUERY + " WHERE lower(c.email) = lower(?) ORDER BY o.created_at DESC", (email,)
    )
    return [OrderRecord(**dict(row)) for row in rows]


def all_orders(conn) -> dict[str, dict]:
    return {row["id"]: dict(row) for row in conn.execute("SELECT * FROM orders")}


def apply_action(conn, action_type: str, order_id: str, args: dict) -> None:
    """Make the change an action stands for. Only guardrails.py calls this, after its checks.

    CAST(... AS NUMERIC) is there for Postgres, whose round(x, 2) only takes exact numbers.
    SQLite accepts it too, so one query serves both.
    """
    if action_type == "issue_refund":
        sql = (
            "UPDATE orders SET refunded_amount = round(CAST(refunded_amount + ? AS NUMERIC), 2)"
            " WHERE id = ?"
        )
        conn.execute(sql, (args["amount"], order_id))
    elif action_type == "update_shipping_address":
        sql = "UPDATE orders SET shipping_address = ? WHERE id = ?"
        conn.execute(sql, (args["new_address"], order_id))
    elif action_type == "issue_store_credit":
        sql = (
            "UPDATE orders SET store_credit_issued ="
            " round(CAST(store_credit_issued + ? AS NUMERIC), 2) WHERE id = ?"
        )
        conn.execute(sql, (args["amount"], order_id))
    else:
        raise ValueError(f"Unknown action type {action_type}")


# Actions: the record of every write, and the approval queue


def add_action(
    conn, key, ticket_id, order_id, action_type, args, status, policy_rule, reason
) -> ApprovalRecord:
    action_id = "act_" + uuid4().hex[:10]
    conn.execute(
        "INSERT INTO actions (id, idempotency_key, ticket_id, order_id, action_type, args_json,"
        " status, policy_rule, reason, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (action_id, key, ticket_id, order_id, action_type, json.dumps(args), status,
         policy_rule, reason, now()),
    )  # fmt: skip
    return get_action(conn, action_id)


def get_action(conn, action_id: str) -> ApprovalRecord | None:
    row = conn.execute("SELECT * FROM actions WHERE id = ?", (action_id,)).fetchone()
    return as_record(row) if row else None


def find_action(conn, key: str) -> ApprovalRecord | None:
    row = conn.execute("SELECT * FROM actions WHERE idempotency_key = ?", (key,)).fetchone()
    return as_record(row) if row else None


def list_actions(
    conn, status: str | None = None, ticket_id: str | None = None
) -> list[ApprovalRecord]:
    # The filters are added only when given. (Postgres can't tell the type of a "? IS NULL"
    # parameter, so the shorter one-query version only worked on SQLite.)
    sql = "SELECT * FROM actions WHERE 1 = 1"
    params = []
    if status is not None:
        sql += " AND status = ?"
        params.append(status)
    if ticket_id is not None:
        sql += " AND ticket_id = ?"
        params.append(ticket_id)
    rows = conn.execute(sql + " ORDER BY created_at", params)
    return [as_record(row) for row in rows]


def decide_action(conn, action_id, status, policy_rule, reason, reviewer, note) -> None:
    conn.execute(
        "UPDATE actions SET status = ?, policy_rule = ?, reason = ?, decided_by = ?,"
        " decision_note = ?, decided_at = ? WHERE id = ?",
        (status, policy_rule, reason, reviewer, note, now(), action_id),
    )
    if status == "blocked":
        # Nothing ran, so give the key back, as for a request blocked at the start. A rejected
        # action keeps its key: a person said no, and the agent must not ask again.
        conn.execute("UPDATE actions SET idempotency_key = NULL WHERE id = ?", (action_id,))


def as_record(row) -> ApprovalRecord:
    fields = dict(row)
    fields["args"] = json.loads(fields.pop("args_json"))
    fields.pop("idempotency_key")
    return ApprovalRecord(**fields)


# Audit log


def add_audit(conn, ticket_id: str, event_type: str, actor: str, details: dict) -> None:
    conn.execute(
        "INSERT INTO audit_log (ticket_id, event_type, actor, details_json, created_at)"
        " VALUES (?, ?, ?, ?, ?)",
        (ticket_id, event_type, actor, json.dumps(details), now()),
    )


def audit_for(conn, ticket_id: str) -> list[AuditEntry]:
    rows = conn.execute("SELECT * FROM audit_log WHERE ticket_id = ? ORDER BY id", (ticket_id,))
    entries = []
    for row in rows:
        fields = dict(row)
        fields["details"] = json.loads(fields.pop("details_json"))
        entries.append(AuditEntry(**fields))
    return entries


# Webhook events


def claim_event(conn, event_id: str, ticket_id: str) -> tuple[str, str | None]:
    """Mark a webhook event as being handled, inside the caller's transaction.

    Returns ("new", None) when this caller should handle it, ("completed", result) when it was
    already handled, and ("processing", None) when another worker is handling it right now.
    A failed event can be claimed again, so a crash never leaves it stuck.

    Each step is a single statement that either claims the event or doesn't, so two deliveries
    arriving at the same moment can't both claim it, on SQLite or Postgres. The event_id
    primary key is what makes the first statement safe.
    """
    inserted = conn.execute(
        "INSERT INTO webhook_events (event_id, ticket_id, status, created_at)"
        " VALUES (?, ?, 'processing', ?) ON CONFLICT (event_id) DO NOTHING",
        (event_id, ticket_id, now()),
    )
    if inserted.rowcount == 1:
        return "new", None
    # Under Postgres READ COMMITTED, another worker can commit status='failed' between our UPDATE
    # and SELECT. Re-attempt the conditional UPDATE so we never return "failed" without first
    # atomically flipping the row to "processing".
    for _ in range(3):
        retried = conn.execute(
            "UPDATE webhook_events SET status = 'processing'"
            " WHERE event_id = ? AND status = 'failed'",
            (event_id,),
        )
        if retried.rowcount == 1:
            return "new", None
        row = conn.execute(
            "SELECT status, result_json FROM webhook_events WHERE event_id = ?", (event_id,)
        ).fetchone()
        if row is None:
            return "processing", None
        if row["status"] != "failed":
            return row["status"], row["result_json"]
    return "processing", None


def finish_event(conn, event_id: str, status: str, result_json: str) -> None:
    conn.execute(
        "UPDATE webhook_events SET status = ?, result_json = ? WHERE event_id = ?",
        (status, result_json, event_id),
    )


# Demo data for Cedar & Clay, a made-up homeware shop. Dates are counted back from today, so
# the order that is 45 days past delivery stays outside the 30-day window whenever you seed.

CUSTOMERS = [
    (1, "maya.patel@example.com", "Maya Patel", "standard"),
    (2, "tom.okafor@example.com", "Tom Okafor", "standard"),
    (3, "grace.lin@example.com", "Grace Lin", "vip"),
    (4, "daniel.reyes@example.com", "Daniel Reyes", "standard"),
    (5, "ruth.adeyemi@example.com", "Ruth Adeyemi", "standard"),
]

ORDERS = [
    # id, customer, status, items, total, refunded, final sale, address, tracking,
    # days since delivery (None if not delivered), days since the order was placed
    ("CC-1001", 1, "delivered", "Stoneware mug set (2)", 34.00, 0, 0,
     "18 Willow Lane, Portland, OR 97205", "1Z84A6201", 6, 11),
    ("CC-1002", 1, "delivered", "Linen duvet cover, king, oat", 148.00, 0, 0,
     "18 Willow Lane, Portland, OR 97205", "1Z84A6355", 9, 14),
    ("CC-1003", 2, "delivered", "Walnut serving board", 62.00, 0, 0,
     "402 Harbor St, Apt 3, Boston, MA 02110", "1Z84A5012", 45, 50),
    ("CC-1004", 2, "delivered", "Speckled vase (clearance)", 45.00, 0, 1,
     "402 Harbor St, Apt 3, Boston, MA 02110", "1Z84A6190", 5, 9),
    ("CC-1005", 4, "processing", "Ceramic table lamp", 89.00, 0, 0,
     "77 Cedar Ave, Austin, TX 78704", None, None, 1),
    ("CC-1006", 4, "shipped", "Jute rug, 5x8", 120.00, 0, 0,
     "77 Cedar Ave, Austin, TX 78704", "1Z84A6788", None, 12),
    ("CC-1007", 5, "delivered", "Glass carafe", 58.00, 58.00, 0,
     "9 Brook Rd, Madison, WI 53703", "1Z84A6011", 12, 16),
    ("CC-1008", 3, "delivered", "Oak side table", 310.00, 0, 0,
     "250 Bay View Dr, San Diego, CA 92101", "1Z84A6420", 8, 13),
    ("CC-1009", 5, "delivered", "Beeswax candle trio", 29.00, 0, 0,
     "9 Brook Rd, Madison, WI 53703", "1Z84A6902", 3, 7),
]  # fmt: skip


def seed_demo_data(conn) -> None:
    def days_ago(days: int | None) -> str | None:
        return None if days is None else (date.today() - timedelta(days=days)).isoformat()

    conn.executemany("INSERT INTO customers (id, email, name, tier) VALUES (?, ?, ?, ?)", CUSTOMERS)
    for order in ORDERS:
        *fields, delivered, created = order
        conn.execute(
            "INSERT INTO orders (id, customer_id, status, items, total_amount, refunded_amount,"
            " final_sale, shipping_address, tracking_number, delivered_at, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (*fields, days_ago(delivered), days_ago(created)),
        )
