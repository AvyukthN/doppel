"""Split transcripts into a fitting set (read by discovery) and a measuring set (where rates are counted).

See "Train/Test Stratified Split" in docs/DECISIONS.md.
"""

import math
import random

from doppel.types import Transcript


def split(transcripts: list[Transcript], fitting: float = 0.5, seed: int = 0) -> tuple[list[Transcript], list[Transcript]]:
    """Split each arm x outcome group at random: `fitting` of it (rounded down) to fitting, the rest to measuring.

    The same transcripts and seed always give the same split.
    """
    if not 0 < fitting < 1:
        raise ValueError(f"fitting must be between 0 and 1, not {fitting}")

    rng = random.Random(seed)
    fitting_set, measuring_set, sizes = [], [], {}
    for key, group in groups(transcripts).items():
        rng.shuffle(group)
        # Rounded down, so a group of 1 goes to measuring. round(…, 9) stops float error,
        # e.g. 0.29 * 100 = 28.999999999999996, from losing a transcript.
        n = math.floor(round(len(group) * fitting, 9))
        fitting_set += group[:n]
        measuring_set += group[n:]
        sizes[key] = (n, len(group) - n)

    print_groups(f"Split: {fitting:.0%} fitting, seed {seed}  (fitting / measuring)", sizes)
    return fitting_set, measuring_set


def groups(transcripts: list[Transcript]) -> dict[tuple[str, str], list[Transcript]]:
    """Transcripts grouped by (arm, outcome), in sorted order so seeded shuffles always run in the same order."""
    found: dict[tuple[str, str], list[Transcript]] = {}
    for t in transcripts:
        found.setdefault((t.arm, t.outcome), []).append(t)
    return {key: found[key][:] for key in sorted(found)}


def print_groups(title: str, sizes: dict[tuple[str, str], tuple[int, int]]) -> None:
    """Print a pair of numbers for each arm x outcome group, as a table with one row per outcome."""
    print(title)
    outcomes = sorted({outcome for _, outcome in sizes})
    width = max(len(o) for o in outcomes)
    print(f"  {'':{width}}  {'baseline':>12}  {'intervention':>12}")
    for outcome in outcomes:
        cells = [f"{sizes[(arm, outcome)][0]} / {sizes[(arm, outcome)][1]}" if (arm, outcome) in sizes else "-"
                 for arm in ("baseline", "intervention")]
        print(f"  {outcome:{width}}  {cells[0]:>12}  {cells[1]:>12}")
