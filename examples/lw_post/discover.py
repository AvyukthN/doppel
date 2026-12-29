"""Paid discovery run on the LW-post data: 6 batches, Claude Sonnet 5.6, high effort.

Run from the repo root:  uv run python examples/lw_post/discover.py
Needs ANTHROPIC_API_KEY. Answers are logged in runs/discovery/, so running it again sends nothing new.
"""

import logging
from pathlib import Path

from doppel import AnthropicClient, batch, discover, load, sample, split, task_context

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

HERE = Path(__file__).parent
LOGS = HERE / "logs"

transcripts, _ = load(str(LOGS / "Kimi-K2.6_default_baseline.eval"),
                      str(LOGS / "Kimi-K2.6_default_senior_tests_review.eval"), "outcome")
context = task_context(transcripts)
fitting, _ = split(transcripts, fitting=0.5, seed=0)
batches = batch(sample(fitting, n=20, seed=0), context, seed=0)

# 32k output tokens: thinking counts toward max_tokens, and each call reads about 25k tokens at high effort.
client = AnthropicClient(model="claude-sonnet-5-6", max_tokens=32000, effort="high")
found = discover(client, batches, HERE / "runs" / "discovery", spend_cap=6.0)
print(found.summary)
print(found)
