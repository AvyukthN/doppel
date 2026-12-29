"""Build a self-contained HTML viewer for an annotation run: pattern rates per arm and outcome, outcomes,
transcripts with highlighted evidence, and the stability comparison between transcript sets.

Everything (codebook, labels, evidence, transcripts) is embedded in one file, so it opens without a server.
"""

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from doppel.annotate import blocks, item_id, read_codebook
from doppel.types import Transcript

TEMPLATE = Path(__file__).parent / "viewer.html"


def build_viewer(annotation_dir: str | Path, codebook: str | Path, transcripts: list[Transcript], out: str | Path,
                 title: str = "Doppel study", model: str = "", cost: float = 0.0) -> Path:
    """Write the viewer to `out`. `transcripts` must include every annotated transcript (to show its text)."""
    folder = Path(annotation_dir)
    codes, sha = read_codebook(codebook)
    labels = pq.read_table(folder / "labels.parquet").to_pylist()
    evidence = pq.read_table(folder / "evidence.parquet").to_pylist()
    by_id = {item_id(t): t for t in transcripts}

    items: dict[str, dict[str, Any]] = {}
    for row in labels:
        iid = row["item_id"]
        if iid not in by_id:
            raise ValueError(f"No transcript given for {iid}")
        if iid not in items:
            items[iid] = {k: row[k] for k in ("arm", "outcome", "group", "sample_id", "epoch")}
            items[iid] |= {"blocks": [[bid, tag, text] for bid, (tag, text) in blocks(by_id[iid]).items()],
                           "labels": {}, "evidence": []}
        items[iid]["labels"][row["code_id"]] = [row["label"], row["occurrences"]]
    grouped = defaultdict(list)
    for e in evidence:
        grouped[e["item_id"]].append([e["code_id"], e["occurrence"], e["block_id"], e["excerpt"], e["problem"]])
    for iid, rows in grouped.items():
        items[iid]["evidence"] = rows

    data = {"codes": [{"id": c.id, "label": c.label, "description": c.description} for c in codes],
            "transcripts": items, "meta": {"model": model, "codebook_sha256": sha, "cost": cost}}
    payload = json.dumps(data).replace("</", "<\\/")  # keep transcript text from closing the script tag
    html = TEMPLATE.read_text().replace("__TITLE__", _escape(title)).replace("__DATA__", payload)
    path = Path(out)
    path.write_text(html)
    return path


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
