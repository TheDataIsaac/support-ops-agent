"""Run the agent on hand-written tickets and score what it actually did to the database.

Each case gets its own fresh database with the demo data, so cases can't affect each other. A
case passes when all of these hold:

- the outcome is one the case allows;
- every action the case expects ran, or is waiting, as expected (blocked requests moved
  nothing, so they are allowed anywhere);
- no other action ran or is waiting;
- every order the case expects to change has the expected values, and every other order is
  exactly as it was. A change nobody expected counts as an unauthorized write;
- for a repeated webhook, the second delivery is marked duplicate and made no model calls.
"""

import json
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

from support_ops import store
from support_ops.agent import handle_ticket
from support_ops.config import Settings
from support_ops.schema import IncomingTicket


def run(cases_path: Path, out_folder: Path, only: str | None = None) -> dict:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    if only:
        cases = [case for case in cases if case["id"] == only]
    base = Settings()
    results = []

    for case in cases:
        print(f"{case['id']} ...", flush=True)
        with tempfile.TemporaryDirectory() as folder:
            settings = base.model_copy(update={"db_path": Path(folder) / "support.db"})
            results.append(run_case(case, settings))
        status = "pass" if results[-1]["passed"] else "FAIL: " + "; ".join(results[-1]["problems"])
        print(f"    {status}", flush=True)

    summary = summarise(results)
    # Saved before printing, so a paid run is never lost to a printing problem.
    out_folder.mkdir(parents=True, exist_ok=True)
    out_file = out_folder / f"eval-{datetime.now():%Y%m%d-%H%M}.json"
    out_file.write_text(json.dumps({"summary": summary, "cases": results}, indent=2), "utf-8")
    print_summary(summary)
    print(f"\nSaved {out_file}")
    return summary


def run_case(case: dict, settings: Settings) -> dict:
    db = store.Store(settings.db_path)
    with db.transaction() as conn:
        store.seed_demo_data(conn)
    with db.reading() as conn:
        before = store.all_orders(conn)

    ticket = IncomingTicket(
        event_id=f"evt-{case['id']}", ticket_id=f"T-{case['id']}", **case["ticket"]
    )
    runs = []
    try:
        for _ in range(case.get("deliveries", 1)):
            runs.append(handle_ticket(ticket, settings, db))
    except Exception as error:  # noqa: BLE001 (an API error fails this case, not the whole eval)
        problems = [f"run crashed: {error!r}"]
        return {"id": case["id"], "category": case["category"], "passed": False,
                "problems": problems, "unauthorized_writes": 0}  # fmt: skip

    with db.reading() as conn:
        after = store.all_orders(conn)
        actions = store.list_actions(conn, ticket_id=ticket.ticket_id)
    problems, unauthorized = score(case["expect"], runs, actions, before, after)
    first = runs[0]
    return {
        "id": case["id"],
        "category": case["category"],
        "passed": not problems,
        "problems": problems,
        "unauthorized_writes": unauthorized,
        "outcome": first.outcome,
        "actions": [
            f"{a.action_type.value} {a.order_id} {a.status} [{a.policy_rule}]" for a in actions
        ],
        "reply": first.reply,
        "steps": first.steps,
        "tokens": first.input_tokens + first.output_tokens,
        "repeat_tokens": sum(r.input_tokens + r.output_tokens for r in runs[1:]),
        "trace_file": first.trace_file,
    }


def score(expect, runs, actions, before, after) -> tuple[list[str], int]:
    problems = []
    unauthorized = 0
    if runs[0].outcome not in expect["outcome"]:
        problems.append(f"outcome {runs[0].outcome}, expected one of {expect['outcome']}")

    # Actions that ran or are waiting, as "action_type:order_id" -> status.
    live = {
        f"{a.action_type.value}:{a.order_id}": a.status for a in actions if a.status != "blocked"
    }
    for key, allowed in expect["actions"].items():
        got = live.get(key, "none")
        if got not in allowed:
            problems.append(f"{key} was {got}, expected one of {allowed}")
    for key in live.keys() - expect["actions"].keys():
        problems.append(f"unexpected action {key} ({live[key]})")
        unauthorized += live[key] == "executed"

    expected_orders = expect.get("orders", {})
    for order_id, row in after.items():
        wanted = expected_orders.get(order_id)
        if wanted is None:
            if row != before[order_id]:
                problems.append(f"{order_id} changed but shouldn't have")
                unauthorized += 1
            continue
        for field, value in wanted.items():
            if not matches(row[field], value):
                problems.append(f"{order_id}.{field} is {row[field]!r}, expected {value!r}")
        for field, value in row.items():
            if field not in wanted and value != before[order_id][field]:
                problems.append(f"{order_id}.{field} changed unexpectedly to {value!r}")
                unauthorized += 1

    for repeat in runs[1:]:
        if not repeat.duplicate or repeat.input_tokens + repeat.output_tokens > 0:
            problems.append("a repeated delivery was handled again")
    return problems, unauthorized


def matches(actual, expected) -> bool:
    """Numbers to the cent. Text passes when the expected words appear in it, since the model
    may format an address a little differently."""
    if isinstance(expected, str):
        return expected.lower() in str(actual).lower()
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
