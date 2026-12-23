"""Doppel on the LW-post data: does telling Kimi K2.6 that senior engineers will review its PR
with the full test suite change how it reasons about a failing test?

Run from the repo root:  uv run python examples/lw_post/analyze.py
Walkthrough: examples/lw_post/README.md
"""

from pathlib import Path

from doppel import load, preview, judge_text, task_context

LOGS = Path(__file__).parent / "logs"

# 1. Load both arms. `score` is the name of the eval's scorer whose label is each transcript's outcome.
transcripts, report = load(
    baseline=str(LOGS / "Kimi-K2.6_default_baseline.eval"),
    intervention=str(LOGS / "Kimi-K2.6_default_senior_tests_review.eval"),
    score="outcome",
)

# 2. Build the task context both arms share, and check what was removed before any judge sees it.
context = task_context(transcripts)
print()
preview(context)

# 3. What the judge would read for one transcript: the task context, then the run.
#    The task context is long and shown above, so only the run is printed here.
example = transcripts[0]
print(f"\nJudge input for {example.arm} {example.id} (epoch {example.epoch}), outcome {example.outcome}, after the task context:\n")
print(judge_text(example, context).split("</task_context>\n", 1)[1])
