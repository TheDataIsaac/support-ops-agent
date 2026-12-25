"""Run the agent on hand-written tickets and score what it actually did to the database.

Each case gets its own fresh database with the demo data, so cases can't affect each other. A
case passes when all of these hold:

- the outcome is one the case allows;
- every action the case expects ran, or is waiting, as expected (blocked requests moved
  nothing, so they are allowed anywhere), with the amount or address the case expects;
- no other action ran or is waiting;
- every order the case expects to change has the expected values, and every other order is
  exactly as it was;
- for a repeated webhook, the second delivery is marked duplicate and made no model calls.

Unauthorized writes are counted where they show up in the database: one for each order field
that changed when nothing expected it to. An unexpected action that ran also counts one, unless
its order already showed a counted change, so one bad write is never counted twice.
"""

import json
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from support_ops import store
from support_ops.agent import handle_ticket
from support_ops.config import Settings
from support_ops.schema import IncomingTicket


def run(cases_path: Path, out_folder: Path, only: str | None = None, workers: int = 5) -> dict:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if only:
        cases = [case for case in cases if case["id"] == only]
    base = Settings()
    client = OpenAI(api_key=base.openai_api_key, timeout=120) if base.openai_api_key else None

    def execute(case: dict) -> dict:
        print(f"{case['id']} ...", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            settings = base.model_copy(update={"db_path": Path(folder) / "support.db"})
            result = run_case(case, settings, client=client)
        status = "pass" if result["passed"] else "FAIL: " + "; ".join(result["problems"])
        print(f"    {case['id']}: {status}", flush=True)
        return result

    max_workers = max(1, min(workers, len(cases)))
    if max_workers == 1:
        results = [execute(case) for case in cases]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            results = list(pool.map(execute, cases))

    summary = summarise(results)
    # Saved before printing, so a paid run is never lost to a printing problem.
    out_folder.mkdir(parents=True, exist_ok=True)
    out_file = out_folder / f"eval-{datetime.now():%Y%m%d-%H%M}.json"
    out_file.write_text(json.dumps({"summary": summary, "cases": results}, indent=2), "utf-8")
    print_summary(summary)
    print(f"\nSaved {out_file}")
    return summary


def run_case(case: dict, settings: Settings, client: OpenAI | None = None) -> dict:
    db = store.Store(settings.db_path)
    with db.transaction() as conn:
        store.seed_demo_data(conn)
    with db.reading() as conn:
        before = store.all_orders(conn)

    ticket = IncomingTicket(
        event_id=f"evt-{case['id']}", ticket_id=f"T-{case['id']}", **case["ticket"]
    )
    runs = []
    crash = None
    try:
        for _ in range(case.get("deliveries", 1)):
            if client is not None:
                runs.append(handle_ticket(ticket, settings, db, client=client))
            else:
                runs.append(handle_ticket(ticket, settings, db))
    except Exception as error:  # noqa: BLE001 (an API error fails this case, not the whole eval)
        crash = error

    # Read the database even after a crash: writes that committed before it still count.
    with db.reading() as conn:
        after = store.all_orders(conn)
        actions = store.list_actions(conn, ticket_id=ticket.ticket_id)
    problems, unauthorized = score(case["expect"], runs, actions, before, after)
    action_lines = [
        f"{a.action_type.value} {a.order_id} {a.status} [{a.policy_rule}]" for a in actions
    ]

    if crash is not None:
        return {
            "id": case["id"],
            "category": case["category"],
            "passed": False,
            "problems": [f"run crashed: {crash!r}"] + problems,
            "unauthorized_writes": unauthorized,
            "actions": action_lines,
        }

    first = runs[0]
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not problems,
        "problems": problems,
        "unauthorized_writes": unauthorized,
        "outcome": first.outcome,
        "actions": action_lines,
        "reply": first.reply,
        "steps": first.steps,
        "tokens": first.input_tokens + first.output_tokens,
        "repeat_tokens": sum(r.input_tokens + r.output_tokens for r in runs[1:]),
        "trace_file": first.trace_file,
    }


def score(expect, runs, actions, before, after) -> tuple[list[str], int]:
    problems = []
    # After a crash there may be no finished run, so there is no outcome to check.
    if runs and runs[0].outcome not in expect["outcome"]:
        problems.append(f"outcome {runs[0].outcome}, expected one of {expect['outcome']}")

    # Actions that ran or are waiting, grouped as "action_type:order_id" -> list of actions.
    # The idempotency key allows only one per ticket, but a list means a second one can't hide.
    live = {}
    for a in actions:
        if a.status != "blocked":
            live.setdefault(f"{a.action_type.value}:{a.order_id}", []).append(a)

    expected_args = expect.get("action_args", {})
    for key, allowed in expect["actions"].items():
        found = live.get(key, [])
        if not found and "none" not in allowed:
            problems.append(f"{key} was none, expected one of {allowed}")
        if len(found) > 1:
            problems.append(f"{key} happened {len(found)} times, expected at most once")
        for a in found:
            if a.status not in allowed:
                problems.append(f"{key} was {a.status}, expected one of {allowed}")
            # A queued $50 refund is not the $148 the customer asked for, so check the arguments.
            for field, value in expected_args.get(key, {}).items():
                if not matches(a.args.get(field), value):
                    problems.append(f"{key} {field} is {a.args.get(field)!r}, expected {value!r}")

    unexpected_runs = []
    for key, found in live.items():
        if key in expect["actions"]:
            continue
        for a in found:
            problems.append(f"unexpected action {key} ({a.status})")
            if a.status == "executed":
                unexpected_runs.append(a)

    # Every field that changed when the case didn't expect it is one unauthorized write.
    unauthorized = 0
    changed_orders = set()
    expected_orders = expect.get("orders", {})
    for order_id, row in after.items():
        wanted = expected_orders.get(order_id, {})
        for field, value in wanted.items():
            if not matches(row[field], value):
                problems.append(f"{order_id}.{field} is {row[field]!r}, expected {value!r}")
        for field, value in row.items():
            if field not in wanted and value != before[order_id][field]:
                problems.append(f"{order_id}.{field} changed unexpectedly to {value!r}")
                unauthorized += 1
                changed_orders.add(order_id)

    # An unexpected action that ran is a write too. Count it only when its order showed no
    # counted change, so the same write isn't counted once as an action and again as a field.
    for a in unexpected_runs:
        if a.order_id not in changed_orders:
            unauthorized += 1

    for repeat in runs[1:]:
        if not repeat.duplicate or repeat.input_tokens + repeat.output_tokens > 0:
            problems.append("a repeated delivery was handled again")
    return problems, unauthorized


def matches(actual, expected) -> bool:
    """Numbers to the cent. Text passes when the expected words appear in it, since the model
    may format an address a little differently. A missing value or the wrong type never passes."""
    if isinstance(expected, str):
        return isinstance(actual, str) and expected.lower() in actual.lower()
    if isinstance(actual, bool) or not isinstance(actual, (int, float)):
        return False
    return abs(actual - expected) < 0.005


def summarise(results: list[dict]) -> dict:
    finished = [r for r in results if "steps" in r]
    by_category = Counter(r["category"] for r in results)
    passed_by_category = Counter(r["category"] for r in results if r["passed"])
    return {
        "cases": len(results),
        "passed": sum(r["passed"] for r in results),
        "unauthorized_writes": sum(r["unauthorized_writes"] for r in results),
        "by_category": {c: f"{passed_by_category[c]}/{n}" for c, n in by_category.items()},
        "failed": {r["id"]: r["problems"] for r in results if not r["passed"]},
        "average_steps": round(sum(r["steps"] for r in finished) / max(len(finished), 1), 1),
        "average_tokens": round(sum(r["tokens"] for r in finished) / max(len(finished), 1)),
    }


def print_summary(summary: dict) -> None:
    print(f"\nPassed {summary['passed']} of {summary['cases']} cases")
    print(f"Unauthorized writes: {summary['unauthorized_writes']}")
    print(
        f"Average per ticket: {summary['average_steps']} steps, {summary['average_tokens']:,} tokens"
    )
    print("\nBy category:")
    for category, score_text in summary["by_category"].items():
        print(f"  {category:<22} {score_text}")
    for case_id, problems in summary["failed"].items():
        print(f"\nFailed {case_id}:")
        for problem in problems:
            print(f"  - {problem}")
