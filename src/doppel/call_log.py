"""The call log: one directory per stage, append-only, which doubles as cache, resume point, cost log and audit trail.

- `calls.jsonl`: one line per attempt, written as soon as the attempt finishes.
- `requests.jsonl`: each distinct input once, by call key.
- `instructions.jsonl`: each distinct set of judge instructions (system prompt) once, by hash.

Statuses (see "Retries & Resume" in docs/DECISIONS.md):
- ok: the call succeeded.
- todo: it failed but will run again, in this run or the next.
- final: it failed and will not run again unless rerun_final is set.
"""

import hashlib
import json
import logging
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

from doppel.client import ErrorKind, Request, Result

log = logging.getLogger(__name__)


class Status(StrEnum):
    OK = "ok"
    TODO = "todo"
    FINAL = "final"


@dataclass
class CallState:
    """What the log says about one call key."""

    status: Status
    attempts: int  # every logged attempt, any outcome
    capped: int  # refused / cut off / invalid output attempts since the last `final`, which share one cap
    last: dict[str, Any]  # the most recent line

    @property
    def tries_used(self) -> int:
        """Capped tries this call has used. A final call that runs again (rerun_final) starts from 0."""
        return 0 if self.status is Status.FINAL else self.capped


@dataclass
class CallLog:
    dir: Path
    states: dict[str, CallState] = field(default_factory=dict)
    _requests: set[str] = field(default_factory=set)
    _instructions: set[str] = field(default_factory=set)

    def __post_init__(self) -> None:
        self.dir = Path(self.dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        for name in ("calls.jsonl", "requests.jsonl", "instructions.jsonl"):
            self._end_with_newline(self.dir / name)
        for record in self._read("calls.jsonl"):
            self._update(record)
        self._requests = {r["key"] for r in self._read("requests.jsonl")}
        self._instructions = {r["sha256"] for r in self._read("instructions.jsonl")}

    def _read(self, name: str) -> list[dict[str, Any]]:
        path = self.dir / name
        if not path.exists():
            return []
        records = []
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                # A run killed mid-write leaves a partial line. Its call has no complete record, so it runs again.
                log.warning("Skipping unreadable line %d of %s (probably a write cut off by a crash)", number, path)
        return records

    @staticmethod
    def _end_with_newline(path: Path) -> None:
        """Keep a partial line left by a crash on its own line, so new records are not glued onto it."""
        if not path.exists() or path.stat().st_size == 0:
            return
        with path.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")

    def _append(self, name: str, record: dict[str, Any]) -> None:
        with (self.dir / name).open("a") as f:
            f.write(json.dumps(record) + "\n")
            f.flush()

    def _update(self, record: dict[str, Any]) -> None:
        state = self.states.get(record["key"])
        if state is None:
            state = self.states[record["key"]] = CallState(Status(record["status"]), 0, 0, record)
        error = ErrorKind(record["error"]) if record["error"] else None
        if state.status is Status.FINAL:
            state.capped = 0  # a final call that runs again (rerun_final) gets a fresh cap
        state.status, state.last = Status(record["status"]), record
        state.attempts += 1
        state.capped += bool(error and error.runner_retries)

    def save_request(self, key: str, request: Request) -> None:
        sha = hashlib.sha256(request.system.encode()).hexdigest()
        if sha not in self._instructions:
            self._append("instructions.jsonl", {"sha256": sha, "text": request.system})
            self._instructions.add(sha)
        if key not in self._requests:
            record = {"key": key, "item_id": request.item_id, "replicate": request.replicate,
                      "instructions_sha256": sha, "prompt": request.prompt, "schema": request.schema}
            if request.shared:  # stored once, like instructions
                shared_sha = hashlib.sha256(request.shared.encode()).hexdigest()
                if shared_sha not in self._instructions:
                    self._append("instructions.jsonl", {"sha256": shared_sha, "text": request.shared})
                    self._instructions.add(shared_sha)
                record["shared_sha256"] = shared_sha
            self._append("requests.jsonl", record)
            self._requests.add(key)

    def record(self, result: Result, status: Status, run_id: str, cost: float) -> dict[str, Any]:
        state = self.states.get(result.key)
        record = {
            "time": datetime.now(UTC).isoformat(),
            "run_id": run_id,
            "attempt": (state.attempts if state else 0) + 1,
            "status": str(status),
            "cost": cost,
            **asdict(result),
            "error": str(result.error) if result.error else None,
        }
        self._append("calls.jsonl", record)
        self._update(record)
        return record


def result_from_record(record: dict[str, Any]) -> Result:
    fields = {k: v for k, v in record.items() if k in Result.__dataclass_fields__}
    fields["error"] = ErrorKind(record["error"]) if record["error"] else None
    return Result(**fields)
