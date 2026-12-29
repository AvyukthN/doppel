"""Paid codebook merge on the discovered patterns: one merge call, then one naming call per merge.

Run from the repo root:  uv run python examples/lw_post/merge.py
Needs ANTHROPIC_API_KEY. Answers are logged in runs/merge/, so running it again sends nothing new.
Review runs/merge/codebook.yaml afterwards.
"""

import logging
from pathlib import Path

from doppel import AnthropicClient, merge

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

RUNS = Path(__file__).parent / "runs"

client = AnthropicClient(model="claude-sonnet-5-6", max_tokens=32000, effort="high")
codebook = merge(client, RUNS / "discovery" / "patterns.jsonl", RUNS / "merge", spend_cap=3.0, seed=0)
print(codebook)
for code in codebook.codes:
    print(f"  {code.id} [{', '.join(code.members)}] {code.label}")
