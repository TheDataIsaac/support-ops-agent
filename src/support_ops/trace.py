"""Write every step of a run to a JSON Lines file, so a wrong answer can be traced back.

One line per event: the run starting, each model call, each tool call, and the run ending. Read
a trace with `support trace <file>`.
"""

import json
import re
import time
from datetime import datetime
from pathlib import Path
from uuid import uuid4

PREVIEW_CHARS = 400  # the trace keeps the start of each tool output


class Tracer:
    def __init__(self, folder: Path, ticket_id: str) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        name = re.sub(r"[^a-z0-9]+", "-", ticket_id.lower()).strip("-")[:40]
        self.path = folder / f"{stamp}-{name}-{uuid4().hex[:6]}.jsonl"

    def log(self, event: str, **fields) -> None:
        line = {"time": datetime.now().isoformat(timespec="seconds"), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(line, ensure_ascii=False) + "\n")


def ms_since(start: float) -> int:
    """Milliseconds since `start`, a value from time.perf_counter()."""
    return round((time.perf_counter() - start) * 1000)


def show(path: Path) -> str:
    """A trace file as a readable timeline."""
    lines = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        e = json.loads(raw)
        if e["event"] == "run_start":
            lines.append(
                f"Ticket {e['ticket_id']} from {e['customer_email']}  (model {e['model']})"
            )
            lines.append(f"Subject: {e['subject']}")
        elif e["event"] == "model_call":
            calls = ", ".join(e["tool_calls"]) or "no tool call"
            lines.append(
                f"step {e['step']:>2}  model  {e['ms']:>6} ms  "
                f"{e['input_tokens']:>6} in / {e['output_tokens']:>5} out  -> {calls}"
            )
        elif e["event"] == "tool_call":
            lines.append(f"         tool   {e['ms']:>6} ms  {e['name']}({e['args']})")
            lines.append(f"                -> {e['output'][:160]}")
        elif e["event"] == "finish_refused":
            lines.append(f"         finish refused: {e['problem'][:160]}")
        elif e["event"] == "run_end":
            lines.append(
                f"End: {e['stopped']}, outcome {e['outcome']}, after {e['steps']} steps, "
                f"{e['input_tokens']} input and {e['output_tokens']} output tokens"
            )
    return "\n".join(lines)
