"""Discovery: ask the judge for reasoning patterns in each batch, then check every excerpt it quotes.

One call per batch: the discovery prompt is the system message, the batch text is the user message.
Calls go through the runner, so they are logged, retried, resumed and capped like any other judge call.
"""

import json
import logging
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from doppel.client import Client, Request
from doppel.judge_input import visible_blocks
from doppel.runner import Summary, run
from doppel.types import Batch, Transcript

log = logging.getLogger(__name__)

PROMPT = Path(__file__).parent / "prompts" / "discovery.md"
ELIGIBLE = ("reasoning", "text", "tool_call")  # the model's own blocks; tool_result and user are context only


def _strict(properties: dict[str, Any]) -> dict[str, Any]:
    """An object with every property required and no others, as structured output needs."""
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


EVIDENCE = _strict({"trace_id": {"type": "string"}, "excerpt": {"type": "string"}})
PATTERN = _strict({"label": {"type": "string"}, "description": {"type": "string"},
                   "evidence": {"type": "array", "items": EVIDENCE}})
SCHEMA = _strict({"patterns": {"type": "array", "items": PATTERN}})


@dataclass
class Evidence:
    trace_id: str
    excerpt: str
    problem: str = ""  # why it was rejected; empty if it was found in an eligible block


@dataclass
class Pattern:
    batch: str  # the item_id of the batch it came from, e.g. "batch-01"
    label: str
    description: str
    evidence: list[Evidence] = field(default_factory=list)  # excerpts found in the transcript
    rejected: list[Evidence] = field(default_factory=list)  # excerpts that failed the check, with the reason


@dataclass
class Discovery:
    patterns: list[Pattern]  # at least one verified excerpt: these go on to merging
    rejected: list[Pattern]  # no verified excerpt left: kept for inspection, not merged
    summary: Summary  # the runner's summary of the calls
    missing: list[str]  # batches with no answer (final or still todo), so no patterns

    def problems(self) -> Counter[str]:
        """How many excerpts were rejected, by reason, across all patterns."""
        return Counter(e.problem for p in self.patterns + self.rejected for e in p.rejected)

    def __str__(self) -> str:
        kept = sum(len(p.evidence) for p in self.patterns)
        lines = [f"Discovery: {len(self.patterns)} patterns kept, {len(self.rejected)} rejected (no verified excerpt); "
                 f"{kept} excerpts verified, {sum(self.problems().values())} rejected"]
        lines += [f"  rejected excerpts, {problem}: {n}" for problem, n in self.problems().most_common()]
        if self.missing:
            lines.append(f"  batches with no answer: {', '.join(self.missing)}")
        return "\n".join(lines)


def requests(batches: list[Batch], prompt: str | Path = PROMPT) -> list[Request]:
    """One request per batch, with item_ids batch-01, batch-02…"""
    system = Path(prompt).read_text()
    return [Request(item_id=_item_id(n), prompt=b.text, schema=SCHEMA, system=system) for n, b in enumerate(batches, 1)]


def check(evidence: dict[str, str], transcripts: dict[str, Transcript]) -> str:
    """Why this excerpt is rejected, or "" if it is an exact, non-empty substring of one eligible block
    of the transcript it names, as the judge saw it."""
    transcript = transcripts.get(evidence["trace_id"])
    excerpt = evidence["excerpt"]
    if transcript is None:
        return "unknown trace_id"
    if not excerpt.strip():
        return "empty excerpt"
    blocks = visible_blocks(transcript)
    if any(excerpt in text for tag, text in blocks if tag in ELIGIBLE):
        return ""
    for tag, text in blocks:
        if excerpt in text:
            return f"quoted from a {tag} block"
    return "not found in the transcript"


def discover(client: Client, batches: list[Batch], log_dir: str | Path, spend_cap: float,
             prompt: str | Path = PROMPT, **run_options: Any) -> Discovery:
    """Run discovery on the batches, check every excerpt, and write patterns.jsonl and rejected_patterns.jsonl
    to log_dir next to the call log. Extra options (concurrency, rerun_final…) go to the runner."""
    reqs = requests(batches, prompt)
    results, summary = run(client, reqs, log_dir, spend_cap=spend_cap, **run_options)
    answers = {r.item_id: r.output for r in results.values() if r.output is not None}  # set only on success

    kept: list[Pattern] = []
    rejected: list[Pattern] = []
    missing: list[str] = []
    for request, b in zip(reqs, batches, strict=True):
        output = answers.get(request.item_id)
        if output is None:
            missing.append(request.item_id)
            log.warning("%s has no answer, so no patterns from its %d transcripts", request.item_id, len(b.transcripts))
            continue
        for found in output["patterns"]:
            pattern = Pattern(request.item_id, found["label"], found["description"])
            for e in found["evidence"]:
                problem = check(e, b.transcripts)
                if problem:
                    pattern.rejected.append(Evidence(e["trace_id"], e["excerpt"], problem))
                else:
                    pattern.evidence.append(Evidence(e["trace_id"], e["excerpt"]))
            (kept if pattern.evidence else rejected).append(pattern)

    out = Path(log_dir)
    _write(out / "patterns.jsonl", kept)
    _write(out / "rejected_patterns.jsonl", rejected)
    discovery = Discovery(kept, rejected, summary, missing)
    log.info("%s", discovery)
    return discovery


def _item_id(n: int) -> str:
    return f"batch-{n:02d}"


def _write(path: Path, patterns: list[Pattern]) -> None:
    """Rewritten on every run from the call log, so it always matches the latest answers."""
    path.write_text("".join(json.dumps(asdict(p)) + "\n" for p in patterns))
