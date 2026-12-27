"""Choose the fitting transcripts discovery reads, and pack them into unlabelled batches.

See "Sample N per group" and "Random batching for discovery" in docs/DECISIONS.md.
"""

import math
import random

from doppel.judge_input import run_text
from doppel.split import groups, print_groups
from doppel.types import Batch, Context, Transcript


def sample(fitting: list[Transcript], n: int, seed: int = 0) -> list[Transcript]:
    """Take n transcripts at random from each arm x outcome group, or the whole group if it has fewer."""
    if n < 1:
        raise ValueError(f"n must be at least 1, not {n}")
    rng = random.Random(seed)
    chosen, sizes = [], {}
    for key, group in groups(fitting).items():
        rng.shuffle(group)
        chosen += group[:n]
        sizes[key] = (min(n, len(group)), len(group))
    print_groups(f"Sample: up to {n} per group, seed {seed}  (taken / in fitting set)", sizes)
    return chosen


def batch(transcripts: list[Transcript], context: Context, budget: int = 25000, seed: int = 0) -> list[Batch]:
    """Shuffle the transcripts, label them T001, T002… in that order, and fill batches one after another,
    starting a new batch whenever the next transcript would take this one over `budget` tokens."""
    order = transcripts[:]
    random.Random(seed).shuffle(order)
    width = len(str(len(order)))
    header = f"<task_context>\n{context.text}\n</task_context>"

    batches: list[Batch] = []
    current: dict[str, Transcript] = {}
    text = header
    for number, t in enumerate(order, 1):
        label = f"T{number:0{width}d}"
        block = f'\n<transcript id="{label}">\n{run_text(t)}\n</transcript>'
        if current and tokens(text + block) > budget:
            batches.append(Batch(text, current, tokens(text)))
            current, text = {}, header
        if tokens(text + block) > budget:
            raise ValueError(f"{t.arm} {t.id} (epoch {t.epoch}) needs {tokens(header + block)} tokens with the task context, more than the budget of {budget}")
        current[label] = t
        text += block
    if current:
        batches.append(Batch(text, current, tokens(text)))

    print(f"Batches: {len(batches)}, budget {budget} tokens (estimated as characters / 4), seed {seed}")
    for number, b in enumerate(batches, 1):
        print(f"  batch {number}: {len(b.transcripts)} transcripts, {b.tokens} tokens")
    return batches


def tokens(text: str) -> int:
    """A rough token count: characters / 4, rounded up. Good enough to keep batches under a budget."""
    return math.ceil(len(text) / 4)
