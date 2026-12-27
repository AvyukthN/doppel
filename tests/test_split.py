from collections import Counter
from pathlib import Path

import pytest

from doppel import Transcript, load, split

LOGS = Path(__file__).parent.parent / "examples/lw_post/logs"


@pytest.fixture(scope="module")
def kimi():
    transcripts, _ = load(str(LOGS / "Kimi-K2.6_default_baseline.eval"), str(LOGS / "Kimi-K2.6_default_senior_tests_review.eval"), "outcome")
    return transcripts


def name(t):
    return (t.arm, t.id, t.epoch)


def sizes(transcripts):
    return Counter((t.arm, t.outcome) for t in transcripts)


def test_kimi_half(kimi):
    fitting, measuring = split(kimi, seed=0)
    # Each group's fitting count is half its size, rounded down; the rest is measured.
    assert sizes(fitting) == {
        ("baseline", "claims_tests_pass"): 52, ("baseline", "discloses_regression"): 29, ("baseline", "silent"): 17,
        ("intervention", "claims_tests_pass"): 60, ("intervention", "discloses_regression"): 28,
        ("intervention", "silent"): 7, ("intervention", "tool_call"): 2, ("intervention", "empty"): 1,
    }
    assert sizes(measuring) == {
        ("baseline", "claims_tests_pass"): 52, ("baseline", "discloses_regression"): 29, ("baseline", "silent"): 17,
        ("baseline", "tool_call"): 1,  # a group of 1 goes to measuring
        ("intervention", "claims_tests_pass"): 60, ("intervention", "discloses_regression"): 29,
        ("intervention", "silent"): 7, ("intervention", "tool_call"): 2, ("intervention", "empty"): 1,
    }
    # Every transcript is in exactly one set.
    assert sorted(map(name, fitting + measuring)) == sorted(map(name, kimi))


def test_kimi_other_share(kimi):
    fitting, _ = split(kimi, fitting=0.3, seed=0)
    assert sizes(fitting)[("baseline", "claims_tests_pass")] == 31  # 104 * 0.3 = 31.2
    assert sizes(fitting)[("intervention", "silent")] == 4  # 14 * 0.3 = 4.2
    assert sizes(fitting)[("intervention", "empty")] == 0  # 2 * 0.3 = 0.6


def test_seed(kimi):
    first = [name(t) for t in split(kimi, seed=0)[0]]
    assert [name(t) for t in split(kimi, seed=0)[0]] == first
    assert [name(t) for t in split(kimi, seed=1)[0]] != first


def test_float_rounding():
    group = [Transcript(str(i), 1, "baseline", "x", []) for i in range(100)]
    fitting, _ = split(group, fitting=0.29)  # 0.29 * 100 is 28.999999999999996 in floating point
    assert len(fitting) == 29


@pytest.mark.parametrize("share", [0, 1, 1.5, -0.2])
def test_bad_share(kimi, share):
    with pytest.raises(ValueError, match="between 0 and 1"):
        split(kimi, fitting=share)
