"""Annotation: label every transcript with every code of a frozen codebook, with verified evidence.

One call per transcript. The judge returns occurrences (code + excerpts with block IDs); our code checks each
excerpt against the block it names. Per transcript and code the label is:
- present: at least one occurrence with a verified excerpt
- unverified: the judge reported the code, but none of its excerpts could be verified
- absent: the judge did not report the code
- missing: the call has no valid answer, so the transcript has no labels (never counted as absent)
"""

import hashlib
import logging
from collections import Counter
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from doppel.client import Client, Request
from doppel.discover import ELIGIBLE, _strict
from doppel.judge_input import visible_blocks
from doppel.runner import Summary, run
from doppel.types import Context, Transcript

log = logging.getLogger(__name__)

PROMPT = Path(__file__).parent / "prompts" / "annotate.md"
SCHEMA = _strict({"annotations": {"type": "array", "items": _strict({
    "pattern_id": {"type": "string"},
    "evidence": {"type": "array", "items": _strict({"block_id": {"type": "string"}, "excerpt": {"type": "string"}})},
})}})
LABELS = ("present", "unverified", "absent", "missing")


@dataclass
class Code:
    id: str
    label: str
    description: str


@dataclass
class Annotation:
    labels: list[dict[str, Any]]  # one row per transcript x code
    evidence: list[dict[str, Any]]  # one row per excerpt the judge gave, with its check result
    summary: Summary
    codebook_sha256: str

    def counts(self) -> Counter[str]:
        return Counter(row["label"] for row in self.labels)

    def __str__(self) -> str:
        counts = self.counts()
        problems = Counter(e["problem"] for e in self.evidence if e["problem"])
        lines = [f"Annotation: {len({r['item_id'] for r in self.labels})} transcripts x "
                 f"{len({r['code_id'] for r in self.labels})} codes; "
                 + ", ".join(f"{k} {counts[k]}" for k in LABELS),
                 f"  excerpts: {sum(not e['problem'] for e in self.evidence)} verified, {sum(problems.values())} rejected"]
        lines += [f"    {p}: {n}" for p, n in problems.most_common()]
        return "\n".join(lines)


def read_codebook(path: str | Path) -> tuple[list[Code], str]:
    """The codes from codebook.yaml, and the file's sha256. Every code needs a label and a description."""
    raw = Path(path).read_bytes()
    codes = [Code(c["id"], c["label"], c["description"]) for c in yaml.safe_load(raw)["codes"]]
    unnamed = [c.id for c in codes if not c.label or not c.description]
    if unnamed:
        raise ValueError(f"Codes without a label or description: {unnamed}; fill them in before annotating")
    if len({c.id for c in codes}) != len(codes):
        raise ValueError("Code IDs in the codebook are not unique")
    return codes, hashlib.sha256(raw).hexdigest()


def blocks(transcript: Transcript) -> dict[str, tuple[str, str]]:
    """The judge-visible blocks of a transcript with IDs: {"B001": (tag, text), …}."""
    found = visible_blocks(transcript)
    width = max(3, len(str(len(found))))
    return {f"B{n:0{width}d}": block for n, block in enumerate(found, 1)}


def shared_input(codes: list[Code], context: Context) -> str:
    """The codebook, then the task context: the same in every call, so it is sent as the cached shared prefix."""
    codebook = "\n".join(f'<code id="{c.id}">\n<label>{c.label}</label>\n<description>{c.description}</description>\n</code>'
                         for c in codes)
    return f"<codebook>\n{codebook}\n</codebook>\n<task_context>\n{context.text}\n</task_context>\n"


def transcript_input(transcript: Transcript) -> str:
    """The transcript with an ID on every block; it follows the shared prefix in the user message."""
    run = "\n".join(f'<{tag} id="{bid}">\n{text}\n</{tag}>' for bid, (tag, text) in blocks(transcript).items())
    return f"<transcript>\n{run}\n</transcript>"


def item_id(transcript: Transcript) -> str:
    return f"{transcript.arm}/{transcript.id}/{transcript.epoch}"


def check_annotations(output: dict[str, Any], code_ids: set[str]) -> str:
    """Unknown code IDs make the whole answer invalid (it will be retried); bad excerpts are handled per excerpt."""
    unknown = sorted({a["pattern_id"] for a in output["annotations"]} - code_ids)
    return f"unknown pattern IDs {unknown}" if unknown else ""


def check_excerpt(block_id: str, excerpt: str, transcript_blocks: dict[str, tuple[str, str]]) -> str:
    """Why this excerpt is rejected, or "" if it is a non-empty exact substring of the eligible block it names."""
    if not excerpt.strip():
        return "empty excerpt"
    if block_id not in transcript_blocks:
        return "unknown block_id"
    tag, text = transcript_blocks[block_id]
    if tag not in ELIGIBLE:
        return f"cites a {tag} block"
    if excerpt in text:
        return ""
    if any(excerpt in other for t, other in transcript_blocks.values() if t in ELIGIBLE):
        return "found in a different block"
    return "not found in the block"


def annotate(client: Client, groups: dict[str, list[Transcript]], codebook: str | Path, context: Context,
             log_dir: str | Path, spend_cap: float, prompt: str | Path = PROMPT, **run_options: Any) -> Annotation:
    """Annotate every transcript in every group (e.g. {"measuring": […], "fitting_unread": […]}). Writes labels.parquet
    and evidence.parquet to log_dir. The codebook is frozen: log_dir remembers its hash and refuses a changed one."""
    codes, sha = read_codebook(codebook)
    out = Path(log_dir)
    out.mkdir(parents=True, exist_ok=True)
    lock = out / "codebook.sha256"
    if lock.exists() and lock.read_text().strip() != sha:
        raise ValueError(f"{codebook} changed since annotation started in {out}; use a new log_dir for a new codebook")
    lock.write_text(sha + "\n")

    code_ids = {c.id for c in codes}
    system = Path(prompt).read_text()
    entries = [(group, t) for group, ts in groups.items() for t in ts]
    shared = shared_input(codes, context)
    requests = [Request(item_id(t), transcript_input(t), SCHEMA, system, shared=shared,
                        check=partial(check_annotations, code_ids=code_ids)) for _, t in entries]
    results, summary = run(client, requests, out, spend_cap=spend_cap, **run_options)
    answers = {r.item_id: r.output for r in results.values() if r.output is not None}

    labels, evidence = [], []
    for group, t in entries:
        iid = item_id(t)
        base = {"item_id": iid, "group": group, "arm": t.arm, "sample_id": t.id, "epoch": t.epoch, "outcome": t.outcome}
        output = answers.get(iid)
        if output is None:
            labels += [base | {"code_id": c.id, "label": "missing", "occurrences": 0} for c in codes]
            continue
        transcript_blocks = blocks(t)
        verified: Counter[str] = Counter()
        reported: set[str] = set()
        for n, a in enumerate(output["annotations"], 1):
            reported.add(a["pattern_id"])
            ok = False
            for e in a["evidence"]:
                problem = check_excerpt(e["block_id"], e["excerpt"], transcript_blocks)
                ok |= not problem
                evidence.append(base | {"code_id": a["pattern_id"], "occurrence": n, "block_id": e["block_id"],
                                        "excerpt": e["excerpt"], "problem": problem})
            verified[a["pattern_id"]] += ok
        for c in codes:
            label = "present" if verified[c.id] else "unverified" if c.id in reported else "absent"
            labels.append(base | {"code_id": c.id, "label": label, "occurrences": verified[c.id]})

    pq.write_table(pa.Table.from_pylist(labels), out / "labels.parquet")
    pq.write_table(pa.Table.from_pylist(evidence, schema=_EVIDENCE), out / "evidence.parquet")
    annotation = Annotation(labels, evidence, summary, sha)
    log.info("%s", annotation)
    return annotation


_EVIDENCE = pa.schema([("item_id", pa.string()), ("group", pa.string()), ("arm", pa.string()), ("sample_id", pa.string()),
                       ("epoch", pa.int64()), ("outcome", pa.string()), ("code_id", pa.string()), ("occurrence", pa.int64()),
                       ("block_id", pa.string()), ("excerpt", pa.string()), ("problem", pa.string())])

