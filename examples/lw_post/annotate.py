"""Paid annotation: label every held-out transcript with every code in the reviewed codebook.

Run from the repo root:  uv run python examples/lw_post/annotate.py
Needs ANTHROPIC_API_KEY. Answers are logged in runs/annotation/, so running it again sends nothing new.

Two groups, kept separate for the stability comparison:
- measuring: the measuring half of the split, never read by discovery
- fitting_unread: the fitting transcripts discovery did not sample
"""

import logging
from pathlib import Path

from doppel import AnthropicClient, annotate, load, sample, split, task_context

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)

HERE = Path(__file__).parent
RUNS = HERE / "runs"


def held_out():
    transcripts, _ = load(str(HERE / "logs" / "Kimi-K2.6_default_baseline.eval"),
                          str(HERE / "logs" / "Kimi-K2.6_default_senior_tests_review.eval"), "outcome")
    context = task_context(transcripts)
    fitting, measuring = split(transcripts, fitting=0.5, seed=0)
    read = {(t.arm, t.id, t.epoch) for t in sample(fitting, n=20, seed=0)}  # what discovery read
    unread = [t for t in fitting if (t.arm, t.id, t.epoch) not in read]
    return {"measuring": measuring, "fitting_unread": unread}, context


if __name__ == "__main__":
    groups, context = held_out()
    client = AnthropicClient(model="claude-sonnet-5-6", max_tokens=32000, effort="medium")
    result = annotate(client, groups, RUNS / "merge" / "codebook.yaml", context, RUNS / "annotation", spend_cap=25.0)
    print(result.summary)
    print(result)
