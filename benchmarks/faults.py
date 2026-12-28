"""Fault injection and checking for the load test. Nothing here is used by Doppel itself.

Each item gets a seeded script of outcomes. A RecordingClient plays the script across processes (it remembers
how far each item got in a side file) and records every call it receives. `check` then compares the call log
with what the client actually returned, using the runner's rules, and counts duplicates and lost calls.
"""

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from doppel.call_log import CallLog, Status
from doppel.client import ErrorKind, Request, Result
from doppel.fake_client import FakeClient
from doppel.runner import MAX_TRIES

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
OK: dict[str, Any] = {"n": 1}

# Chance that any one attempt fails, by kind. Access errors are left out: they stop the run by design.
RATES = {
    ErrorKind.RATE_LIMITED: 0.05,
    ErrorKind.SERVER: 0.02,
    ErrorKind.NETWORK: 0.01,
    ErrorKind.REFUSED: 0.02,
    ErrorKind.INVALID_OUTPUT: 0.01,
    ErrorKind.BAD_REQUEST: 0.005,
}
Step = dict[str, Any] | ErrorKind


def make_requests(n: int, prompt_chars: int = 1000) -> list[Request]:
    return [Request(item_id=f"item-{i:06d}", prompt=f"transcript {i} " + "x" * prompt_chars, schema=SCHEMA) for i in range(n)]


def make_script(n: int, seed: int, rates: dict[ErrorKind, float] = RATES) -> dict[str, list[Step]]:
    """Every attempt fails with the given chances, independently. Scripts are long enough never to run out."""
    rng = random.Random(seed)
    kinds, weights = list(rates), list(rates.values())
    script: dict[str, list[Step]] = {}
    for i in range(n):
        steps: list[Step] = []
        for _ in range(20):
            if rng.random() < sum(weights):
                steps.append(rng.choices(kinds, weights)[0])
            else:
                steps.append(OK)
        script[f"item-{i:06d}"] = steps
    return script


@dataclass
class RecordingClient(FakeClient):
    """A FakeClient whose position in each item's script survives process restarts, and which records each call."""

    record_path: Path = Path("sent.jsonl")

    def __post_init__(self) -> None:
        self.sends: Counter[str] = Counter()
        if self.record_path.exists():
            for line in self.record_path.read_text().splitlines():
                record = _parse(line)
                if record and record["event"] == "sent":
                    self.sends[record["item_id"]] += 1

    async def call(self, request: Request) -> Result:
        step_index = self.sends[request.item_id]
        self.sends[request.item_id] += 1
        self._write({"event": "sent", "item_id": request.item_id, "step": step_index})
        steps = self.script[request.item_id]
        result = await FakeClient(script={request.item_id: [steps[step_index]]}, delay=self.delay,
                                  settings=self.settings, output_tokens=self.output_tokens).call(request)
        self._write({"event": "returned", "item_id": request.item_id, "error": str(result.error) if result.error else None})
        return result

    def _write(self, record: dict[str, Any]) -> None:
        with self.record_path.open("a") as f:
            f.write(json.dumps(record) + "\n")


def _parse(line: str) -> dict[str, Any] | None:
    try:
        return json.loads(line)
    except json.JSONDecodeError:
        return None  # cut off by a kill


def expected_status(errors: list[str | None]) -> Status:
    """The runner's rules, written out independently: what status should this sequence of logged outcomes end in?"""
    status, capped = Status.TODO, 0
    for error in errors:
        kind = ErrorKind(error) if error else None
        if kind is None:
            return Status.OK
        if kind.temporary:
            status = Status.TODO
        elif kind.runner_retries:
            capped += 1
            status = Status.FINAL if capped >= MAX_TRIES else Status.TODO
        else:
            status = Status.FINAL
        if status is Status.FINAL:
            return status
    return status


def check(log_dir: Path, record_path: Path, n: int) -> dict[str, int]:
    """Compare the call log with what the client really did. Every count except `resent_in_flight` should be 0."""
    logged: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
    for line in (log_dir / "calls.jsonl").read_text().splitlines():
        record = _parse(line)
        if record:
            logged[record["item_id"]].append(record)
    records = [r for r in map(_parse, record_path.read_text().splitlines()) if r]
    sent = Counter(r["item_id"] for r in records if r["event"] == "sent")
    states = CallLog(log_dir).states

    oks = Counter(item for item, rs in logged.items() for r in rs if r["status"] == "ok")
    return {
        "items": n,
        "sends": sum(sent.values()),
        "logged_attempts": sum(len(rs) for rs in logged.values()),
        # a call sent but not logged was in flight when the process was killed, so it was sent again
        "resent_in_flight": sum(sent.values()) - sum(len(rs) for rs in logged.values()),
        "duplicate_ok": sum(c - 1 for c in oks.values() if c > 1),  # paid again after already succeeding
        "lost": n - sum(1 for s in states.values() if s.status in (Status.OK, Status.FINAL)),
        "wrong_status": sum(
            1 for item, rs in logged.items() if states[rs[-1]["key"]].status is not expected_status([r["error"] for r in rs])
        ),
        "ok": sum(1 for s in states.values() if s.status is Status.OK),
        "final": sum(1 for s in states.values() if s.status is Status.FINAL),
    }
