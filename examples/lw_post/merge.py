"""Paid codebook merge for one study: one merge call, then one naming call per merge.

Run from the repo root:  uv run python examples/lw_post/merge.py <study>
Needs ANTHROPIC_API_KEY. Answers are logged in runs/<study>/merge/, so running it again sends nothing new.
Review runs/<study>/merge/codebook.yaml afterwards.
"""

import logging

from studies import runs, study_from_argv

from doppel import AnthropicClient, merge

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

study = study_from_argv()
client = AnthropicClient(model="claude-sonnet-5-6", max_tokens=32000, effort="high")
codebook = merge(client, runs(study) / "discovery" / "patterns.jsonl", runs(study) / "merge", spend_cap=3.0, seed=0)
print(codebook)
for code in codebook.codes:
    print(f"  {code.id} [{', '.join(code.members)}] {code.label}")
