"""Codebook merging: one call proposes merges of discovered patterns, then one call per merge names it from
its excerpts alone. The result is codebook.yaml, for the user to review and edit before annotation.

Patterns get IDs in file order (P01, P02…) and their verified excerpts get P01.1, P01.2… Patterns in no
merge stay as their own code with their discovery label and description.
"""

import json
import logging
import random
from collections import Counter
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any

import yaml

from doppel.client import Client, Request
from doppel.discover import _strict
from doppel.runner import Summary, run

log = logging.getLogger(__name__)

PROMPTS = Path(__file__).parent / "prompts"
MERGE_PROMPT, NAME_PROMPT = PROMPTS / "merge.md", PROMPTS / "name.md"

_strings = {"type": "array", "items": {"type": "string"}}
MERGE_SCHEMA = _strict({"merges": {"type": "array", "items": _strict(
    {"pattern_ids": _strings, "reason": {"type": "string"}, "evidence": _strings})}})
NAME_SCHEMA = _strict({"label": {"type": "string"}, "description": {"type": "string"}})


@dataclass
class Source:
    """One discovered pattern, as read from patterns.jsonl."""

    id: str  # P01, P02… in file order
    batch: str
    label: str
    description: str
    excerpts: dict[str, dict[str, str]]  # excerpt id (P01.1) -> {"trace_id", "excerpt"}


@dataclass
class Code:
    id: str  # C01, C02…
    label: str | None  # None if naming failed
    description: str | None
    members: list[str]  # pattern IDs
    merge_reason: str = ""  # empty for a pattern that was not merged
    merge_evidence: list[str] = field(default_factory=list)


@dataclass
class Codebook:
    codes: list[Code]
    sources: dict[str, Source]
    summaries: list[Summary]  # the merge run, then the naming run
    unnamed: list[str]  # merged codes whose naming call failed

    @property
    def cost(self) -> float:
        return sum(s.cost for s in self.summaries)

    def __str__(self) -> str:
        merged = [c for c in self.codes if c.merge_reason]
        lines = [f"Codebook: {len(self.codes)} codes from {len(self.sources)} patterns "
                 f"({len(merged)} merged codes covering {sum(len(c.members) for c in merged)} patterns, "
                 f"{len(self.codes) - len(merged)} kept as discovered); cost ${self.cost:.4f}"]
        if self.unnamed:
            lines.append(f"  naming failed for: {', '.join(self.unnamed)}")
        return "\n".join(lines)


def read_patterns(path: str | Path) -> dict[str, Source]:
    """patterns.jsonl -> {P01: Source…}, numbered in file order. Only verified excerpts are kept."""
    sources = {}
    lines = Path(path).read_text().splitlines()
    width = max(2, len(str(len(lines))))
    for n, line in enumerate(lines, 1):
        p = json.loads(line)
        pid = f"P{n:0{width}d}"
        excerpts = {f"{pid}.{i}": {"trace_id": e["trace_id"], "excerpt": e["excerpt"]}
                    for i, e in enumerate(p["evidence"], 1)}
        sources[pid] = Source(pid, p["batch"], p["label"], p["description"], excerpts)
    return sources


def merge_input(sources: dict[str, Source], seed: int) -> str:
    """Every pattern as a <pattern> block, in an order shuffled with the seed. Batch names are left out."""
    order = list(sources.values())
    random.Random(seed).shuffle(order)
    blocks = []
    for s in order:
        excerpts = "\n".join(f'<excerpt id="{eid}">\n{e["excerpt"]}\n</excerpt>' for eid, e in s.excerpts.items())
        blocks.append(f'<pattern id="{s.id}">\n<label>{s.label}</label>\n<description>{s.description}</description>\n'
                      f"{excerpts}\n</pattern>")
    return "\n\n".join(blocks)


def check_merges(output: dict[str, Any], sources: dict[str, Source]) -> str:
    """Why the proposed merges break the rules in the merge prompt, or "" if they don't."""
    problems = []
    seen: Counter[str] = Counter()
    for n, m in enumerate(output["merges"], 1):
        ids = m["pattern_ids"]
        unknown = [i for i in ids if i not in sources]
        if unknown:
            problems.append(f"merge {n}: unknown pattern IDs {unknown}")
        if len(set(ids)) < 2:
            problems.append(f"merge {n}: fewer than two distinct patterns")
        if len(set(ids)) != len(ids):
            problems.append(f"merge {n}: a pattern is listed twice")
        seen.update(set(ids))
        own = {eid for i in ids if i in sources for eid in sources[i].excerpts}
        outside = [e for e in m["evidence"] if e not in own]
        if outside:
            problems.append(f"merge {n}: evidence not from its own patterns' excerpts {outside}")
        uncited = [i for i in dict.fromkeys(ids) if i in sources and not any(e.startswith(i + ".") for e in m["evidence"])]
        if uncited:
            problems.append(f"merge {n}: no evidence cited from {uncited}")
    repeated = sorted(i for i, c in seen.items() if c > 1)
    if repeated:
        problems.append(f"patterns in more than one merge: {repeated}")
    return "; ".join(problems)


def name_input(members: list[Source], seed: int) -> str:
    """The merged patterns' excerpts only, shuffled and renumbered E01, E02…, so neither their labels nor
    which pattern each came from is visible."""
    excerpts = [e["excerpt"] for s in members for e in s.excerpts.values()]
    random.Random(seed).shuffle(excerpts)
    return "\n\n".join(f'<excerpt id="E{n:02d}">\n{text}\n</excerpt>' for n, text in enumerate(excerpts, 1))


def merge(client: Client, patterns: str | Path, log_dir: str | Path, spend_cap: float, seed: int = 0,
          merge_prompt: str | Path = MERGE_PROMPT, name_prompt: str | Path = NAME_PROMPT,
          **run_options: Any) -> Codebook:
    """Propose merges, name each merged code, and write codebook.yaml to log_dir. spend_cap covers both steps."""
    sources = read_patterns(patterns)
    request = Request("merge", merge_input(sources, seed), MERGE_SCHEMA, Path(merge_prompt).read_text(),
                      check=partial(check_merges, sources=sources))
    results, merge_summary = run(client, [request], log_dir, spend_cap=spend_cap, **run_options)
    output = next((r.output for r in results.values() if r.output is not None), None)
    if output is None:
        raise RuntimeError(f"The merge call has no valid answer ({merge_summary.statuses}); see {log_dir}/calls.jsonl")
    merges = output["merges"]

    system = Path(name_prompt).read_text()
    naming = [Request(f"code-{n:02d}", name_input([sources[i] for i in m["pattern_ids"]], seed), NAME_SCHEMA, system)
              for n, m in enumerate(merges, 1)]
    named, name_summary = run(client, naming, log_dir, spend_cap=spend_cap - merge_summary.cost, **run_options)
    names = {r.item_id: r.output for r in named.values() if r.output is not None}

    codes, unnamed = [], []
    for req, m in zip(naming, merges, strict=True):
        name = names.get(req.item_id)
        if name is None:
            unnamed.append(req.item_id)
            log.warning("%s (%s) has no name; fill it in by hand", req.item_id, ", ".join(m["pattern_ids"]))
        codes.append(Code("", name["label"] if name else None, name["description"] if name else None,
                          m["pattern_ids"], m["reason"], m["evidence"]))
    merged = {i for m in merges for i in m["pattern_ids"]}
    codes += [Code("", s.label, s.description, [s.id]) for s in sources.values() if s.id not in merged]
    for n, code in enumerate(codes, 1):
        code.id = f"C{n:02d}"
    assert sorted(i for c in codes for i in c.members) == sorted(sources), "every pattern is in exactly one code"

    codebook = Codebook(codes, sources, [merge_summary, name_summary], [f"C{n:02d}" for n, r in enumerate(naming, 1)
                                                                         if r.item_id in unnamed])
    write_yaml(codebook, Path(log_dir) / "codebook.yaml", patterns, seed)
    log.info("%s", codebook)
    return codebook


def write_yaml(codebook: Codebook, path: Path, patterns: str | Path, seed: int) -> None:
    """The codebook for review: each code with its members' original labels and verified excerpts."""
    codes = []
    for c in codebook.codes:
        code: dict[str, Any] = {"id": c.id, "label": c.label, "description": c.description,
                                "origin": "merged" if c.merge_reason else "discovered"}
        if c.merge_reason:
            code |= {"merge_reason": c.merge_reason, "merge_evidence": c.merge_evidence}
        code["patterns"] = [{"id": i, "batch": codebook.sources[i].batch, "label": codebook.sources[i].label,
                             "excerpts": {eid: e["excerpt"] for eid, e in codebook.sources[i].excerpts.items()}}
                            for i in c.members]
        codes.append(code)
    document = {"source": str(patterns), "seed": seed, "codes": codes}
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True, width=120))
