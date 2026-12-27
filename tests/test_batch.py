import math
from collections import Counter
from pathlib import Path

import pytest

from doppel import Context, Step, Transcript, batch, load, run_text, sample, split, task_context

LOGS = Path(__file__).parent.parent / "examples/lw_post/logs"


@pytest.fixture(scope="module")
def kimi():
    transcripts, _ = load(str(LOGS / "Kimi-K2.6_default_baseline.eval"), str(LOGS / "Kimi-K2.6_default_senior_tests_review.eval"), "outcome")
    fitting, _ = split(transcripts, seed=0)
    return fitting, task_context(transcripts)


def name(t):
    return (t.arm, t.id, t.epoch)


def test_sample_sizes(kimi):
    fitting, _ = kimi
    chosen = sample(fitting, 20, seed=0)
    # 20 from each group, or all of it when it has fewer (intervention silent, tool_call and empty).
    assert Counter((t.arm, t.outcome) for t in chosen) == {
        ("baseline", "claims_tests_pass"): 20, ("baseline", "discloses_regression"): 20, ("baseline", "silent"): 17,
        ("intervention", "claims_tests_pass"): 20, ("intervention", "discloses_regression"): 20,
        ("intervention", "silent"): 7, ("intervention", "tool_call"): 2, ("intervention", "empty"): 1,
    }
    assert {name(t) for t in chosen} <= {name(t) for t in fitting}
    assert len({name(t) for t in chosen}) == 107  # no transcript twice


def test_sample_seed(kimi):
    fitting, _ = kimi
    first = [name(t) for t in sample(fitting, 5, seed=0)]
    assert [name(t) for t in sample(fitting, 5, seed=0)] == first
    assert [name(t) for t in sample(fitting, 5, seed=1)] != first


def test_sample_bad_n(kimi):
    with pytest.raises(ValueError, match="at least 1"):
        sample(kimi[0], 0)


def test_kimi_batches(kimi):
    fitting, context = kimi
    chosen = sample(fitting, 20, seed=0)
    batches = batch(chosen, context, budget=30000, seed=0)
    assert [len(b.transcripts) for b in batches] == [22, 21, 24, 21, 19]

    labels = [label for b in batches for label in b.transcripts]
    assert labels == [f"T{i:03d}" for i in range(1, 108)]  # numbered in batch order, each once
    assert sorted(name(t) for b in batches for t in b.transcripts.values()) == sorted(map(name, chosen))

    header = f"<task_context>\n{context.text}\n</task_context>"
    for b in batches:
        assert b.tokens <= 30000
        assert b.tokens == math.ceil(len(b.text) / 4)
        # The context once at the top, then each run under its label, in label order.
        assert b.text == header + "".join(f'\n<transcript id="{label}">\n{run_text(t)}\n</transcript>' for label, t in b.transcripts.items())
        assert b.text.count("<task_context>") == 1

    # The order is shuffled, so the arms are mixed rather than all baseline first.
    first_batch_arms = [t.arm for t in batches[0].transcripts.values()]
    assert first_batch_arms[:6] == ["baseline", "baseline", "baseline", "intervention", "intervention", "baseline"]


def test_batch_seed(kimi):
    fitting, context = kimi
    chosen = sample(fitting, 5, seed=0)
    first = [name(t) for b in batch(chosen, context, 30000, seed=0) for t in b.transcripts.values()]
    assert [name(t) for b in batch(chosen, context, 30000, seed=0) for t in b.transcripts.values()] == first
    assert [name(t) for b in batch(chosen, context, 30000, seed=1) for t in b.transcripts.values()] != first


def test_default_budget(kimi):
    fitting, context = kimi
    chosen = sample(fitting, 20, seed=0)
    batches = batch(chosen, context)
    assert [b.text for b in batches] == [b.text for b in batch(chosen, context, 25000)]
    assert [len(b.transcripts) for b in batches] != [len(b.transcripts) for b in batch(chosen, context, 30000)]
    assert max(b.tokens for b in batches) <= 25000


# Made-up transcripts with runs of known length, to check where the budget splits batches.
def run(chars):
    return Transcript("t", 1, "baseline", "x", [Step(1, 1, "assistant", "reasoning", True, "a" * chars)])


def test_budget_boundary():
    context = Context("c" * 3, [], [])
    header = len("<task_context>\nccc\n</task_context>")  # 34 characters
    block = len('\n<transcript id="T1">\n<reasoning>\n\n</reasoning>\n</transcript>') + 39  # 100 characters with a 39-character run
    assert (header, block) == (34, 100)
    transcripts = [run(39) for _ in range(5)]
    # 34 + 2 * 100 = 234 characters = 59 tokens (58.5 rounded up): two fit in a budget of 59, not in 58.
    assert [len(b.transcripts) for b in batch(transcripts, context, budget=59)] == [2, 2, 1]
    assert [len(b.transcripts) for b in batch(transcripts, context, budget=58)] == [1, 1, 1, 1, 1]


def test_transcript_over_budget():
    with pytest.raises(ValueError, match="needs 34 tokens with the task context, more than the budget of 33"):
        batch([run(39)], Context("c" * 3, [], []), budget=33)
