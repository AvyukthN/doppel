"""Paid discovery run for one study: Claude Sonnet 5.6, high effort.

Run from the repo root:  uv run python examples/lw_post/discover.py <study>
Needs ANTHROPIC_API_KEY. Answers are logged in runs/<study>/discovery/, so running it again sends nothing new.
"""

import logging

from studies import discovery_sample, runs, study_from_argv

from doppel import AnthropicClient, batch, discover

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

study = study_from_argv()
_, read, context = discovery_sample(study)
batches = batch(read, context, seed=0)

# 32k output tokens: thinking counts toward max_tokens, and each call reads about 25k tokens at high effort.
client = AnthropicClient(model="claude-sonnet-5-6", max_tokens=32000, effort="high")
found = discover(client, batches, runs(study) / "discovery", spend_cap=6.0)
print(found.summary)
print(found)
