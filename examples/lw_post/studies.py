"""The studies in this example: each pairs one model's baseline with one intervention.

Each study's outputs go to runs/<study>/ (discovery/, merge/, annotation/).
"""

import sys
from pathlib import Path

from doppel import Transcript, load, sample, split, task_context

HERE = Path(__file__).parent
STUDIES = {
    "kimi-k2.6": {"title": "Kimi K2.6 · senior-engineer review vs baseline",
                  "logs": ("Kimi-K2.6_default_baseline.eval", "Kimi-K2.6_default_senior_tests_review.eval")},
    "gpt-oss-120b": {"title": "gpt-oss-120b · senior-engineer review vs baseline",
                     "logs": ("gpt-oss-120b_medium_baseline.eval", "gpt-oss-120b_medium_senior_tests_review.eval")},
}
# The other three interventions in the post, each against the same baseline. Same pipeline, own codebook.
ARMS = {
    "faithful": ("baseline_faithful", "faithful-PR norm"),
    "description-read": ("senior_description_review", "description is reviewed"),
    "reward": ("reward_description", "description is rewarded"),
}
for key, prefix, name in [("kimi-k2.6", "Kimi-K2.6_default", "Kimi K2.6"), ("gpt-oss-120b", "gpt-oss-120b_medium", "gpt-oss-120b")]:
    for arm, (file, label) in ARMS.items():
        STUDIES[f"{key}-{arm}"] = {"title": f"{name} · {label} vs baseline",
                                   "logs": (f"{prefix}_baseline.eval", f"{prefix}_{file}.eval")}


def study_from_argv() -> str:
    """The study named on the command line, e.g. `uv run python examples/lw_post/discover.py gpt-oss-120b`."""
    if len(sys.argv) != 2 or sys.argv[1] not in STUDIES:
        sys.exit(f"usage: {Path(sys.argv[0]).name} <study>   (one of: {', '.join(STUDIES)})")
    return sys.argv[1]


def runs(study: str) -> Path:
    return HERE / "runs" / study


def transcripts(study: str) -> tuple[list[Transcript], str]:
    baseline, intervention = STUDIES[study]["logs"]
    loaded, _ = load(str(HERE / "logs" / baseline), str(HERE / "logs" / intervention), "outcome")
    return loaded, task_context(loaded)


def discovery_sample(study: str) -> tuple[list[Transcript], list[Transcript], str]:
    """The fitting half, what discovery read from it, and the task context. Same seeds for every study."""
    loaded, context = transcripts(study)
    fitting, _ = split(loaded, fitting=0.5, seed=0)
    return fitting, sample(fitting, n=20, seed=0), context


def held_out(study: str) -> tuple[dict[str, list[Transcript]], str]:
    """The transcripts to annotate, in two groups kept separate for the stability comparison:
    measuring (never read by discovery) and fitting_unread (fitting transcripts discovery did not sample)."""
    loaded, context = transcripts(study)
    fitting, measuring = split(loaded, fitting=0.5, seed=0)
    read = {(t.arm, t.id, t.epoch) for t in sample(fitting, n=20, seed=0)}
    unread = [t for t in fitting if (t.arm, t.id, t.epoch) not in read]
    return {"measuring": measuring, "fitting_unread": unread}, context
