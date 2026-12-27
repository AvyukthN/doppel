"""The data Doppel works with: transcripts made of steps, and the loading report."""

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Step:
    """One piece of a message: its reasoning, its text, one tool call, or one tool result."""

    number: int  # position in the transcript, counting from 1
    message: int  # index of the message it came from in the sample's message list, counting from 0
    role: str  # system, user, assistant or tool
    type: str  # reasoning, text, tool_call or tool_result (other Inspect content keeps its own type, e.g. image)
    generated: bool  # True if it happened during the run, False if it was given to the model
    text: str


@dataclass
class Transcript:
    id: str
    epoch: int
    arm: str  # baseline or intervention
    outcome: str  # the label the eval's scorer gave
    steps: list[Step]


@dataclass
class Context:
    """The task context shown to the judge, and what was taken out to build it."""

    text: str
    removed: list[tuple[str, str]]  # (arm, text) for each piece of prompt left out
    flags: list[str]  # removals the user should check before any judge call


@dataclass
class Batch:
    """One discovery request's transcripts: the shared task context once, then each run under a neutral label."""

    text: str
    transcripts: dict[str, Transcript]  # label (e.g. "T001") -> transcript; the judge sees only the label
    tokens: int  # estimated as characters / 4, rounded up


@dataclass
class Issue:
    arm: str
    case: str  # e.g. "no reasoning"; see the table in docs/DECISIONS.md
    sample: str  # "<id> (epoch <n>)", or "whole log" for problems with the log itself
    dropped: bool


@dataclass
class Report:
    """Everything loading counted, dropped or warned about."""

    total: Counter = field(default_factory=Counter)  # counted transcripts per arm
    kept: Counter = field(default_factory=Counter)  # transcripts used in analysis, per arm
    issues: list[Issue] = field(default_factory=list)

    def count(self, arm: str, case: str) -> int:
        return sum(i.arm == arm and i.case == case for i in self.issues)

    def __str__(self) -> str:
        lines = []
        for arm in ("baseline", "intervention"):
            lines.append(f"{arm}: {self.total[arm]} counted, {self.kept[arm]} kept")
            for case in dict.fromkeys(i.case for i in self.issues if i.arm == arm):
                found = [i for i in self.issues if i.arm == arm and i.case == case]
                action = "dropped" if found[0].dropped else "warning"
                lines.append(f"  {action}: {case}: {len(found)} — " + ", ".join(i.sample for i in found))
        return "\n".join(lines)
