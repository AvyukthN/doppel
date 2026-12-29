"""Paid annotation for one study: label every held-out transcript with every code in the study's codebook.

Run from the repo root:  uv run python examples/lw_post/annotate.py <study>
Needs ANTHROPIC_API_KEY. Answers are logged in runs/<study>/annotation/, so running it again sends nothing new.
The groups (measuring, fitting_unread) are described in studies.held_out.
"""

import logging

from studies import held_out, runs, study_from_argv

from doppel import AnthropicClient, annotate

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

study = study_from_argv()
groups, context = held_out(study)
client = AnthropicClient(model="claude-sonnet-5-6", max_tokens=32000, effort="medium")
result = annotate(client, groups, runs(study) / "merge" / "codebook.yaml", context, runs(study) / "annotation", spend_cap=25.0)
print(result.summary)
print(result)
