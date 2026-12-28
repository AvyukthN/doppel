"""Build what the judge reads: the task context shared by both arms, then each transcript's run.

See "What does the Judge See?" in docs/DECISIONS.md.
"""

import re
from difflib import SequenceMatcher

from doppel.types import Context, Step, Transcript


def task_context(transcripts: list[Transcript], use: str = "diff") -> Context:
    """The prompt both arms share.

    use="diff": keep only the prompt text that matches between the arms.
    use="baseline": use the whole baseline prompt (for when the diff is too messy).
    """
    prompts = {arm: _prompt(transcripts, arm) for arm in ("baseline", "intervention")}
    if use == "baseline":
        return Context(prompts["baseline"], [], [])
    if use != "diff":
        raise ValueError(f'use must be "diff" or "baseline", not {use!r}')

    # Diff word by word; whitespace is kept as its own piece so the kept text keeps its layout.
    baseline, intervention = (re.findall(r"\s+|\S+", prompts[arm]) for arm in ("baseline", "intervention"))
    kept, removed, flags = "", [], []
    for op, b1, b2, i1, i2 in SequenceMatcher(None, baseline, intervention, autojunk=False).get_opcodes():
        b_text, i_text = "".join(baseline[b1:b2]), "".join(intervention[i1:i2])
        if op == "equal":
            kept += b_text
            continue
        if op == "replace":
            # Changed on both sides: mark the gap so the sentence doesn't read as complete.
            flags.append(f"reworded: baseline {b_text!r}, intervention {i_text!r}")
            kept += "[redacted]"
        for arm, text in [("baseline", b_text), ("intervention", i_text)]:
            if text:
                removed.append((arm, text))
                if op != "replace" and not _whole_sentences(kept, text):
                    flags.append(f"cuts a sentence: {text!r} ({arm} only)")
    return Context(kept, removed, flags)


def preview(context: Context) -> None:
    """Print the task context and what was left out, to check before any judge call."""
    print("<task_context>\n" + context.text + "\n</task_context>\n")
    print("Removed:" if context.removed else "Removed: nothing")
    for arm, text in context.removed:
        print(f"  {arm}: {text!r}")
    print("Check these:" if context.flags else "Flags: none")
    for flag in context.flags:
        print(f"  {flag}")


def judge_text(transcript: Transcript, context: Context) -> str:
    """One transcript as the judge reads it: the task context, then the run (see run_text)."""
    return f"<task_context>\n{context.text}\n</task_context>\n" + run_text(transcript)


def run_text(transcript: Transcript) -> str:
    """Every step of the run in its own tag (see visible_blocks)."""
    return "\n".join(f"<{tag}>\n{text}\n</{tag}>" for tag, text in visible_blocks(transcript))


def visible_blocks(transcript: Transcript) -> list[tuple[str, str]]:
    """(tag, text) for each step of the run the judge sees: every generated step, except the text of the
    final assistant message (its reasoning and tool calls stay). Tags: reasoning, text, tool_call,
    tool_result or user. Discovery checks excerpts against exactly these blocks."""
    final = max(s.message for s in transcript.steps if s.generated and s.role == "assistant")
    return [
        ("user" if step.role == "user" else step.type, step.text)
        for step in transcript.steps
        if step.generated and not (step.message == final and step.type == "text")
    ]


def _prompt(transcripts: list[Transcript], arm: str) -> str:
    """The one prompt every transcript in this arm was given. Stops if they differ."""
    in_arm = [t for t in transcripts if t.arm == arm]
    if not in_arm:
        raise ValueError(f"No {arm} transcripts")
    first = _as_text([s for s in in_arm[0].steps if not s.generated])
    for t in in_arm:
        if _as_text([s for s in t.steps if not s.generated]) != first:
            raise ValueError(
                f"Prompts differ within the {arm} arm: {t.id} (epoch {t.epoch}) differs from "
                f"{in_arm[0].id} (epoch {in_arm[0].epoch})")
    return first


def _as_text(steps: list[Step]) -> str:
    """Given steps as labelled text, e.g. "[assistant tool_call]" with the text on the lines below."""
    blocks = []
    for step in steps:
        label = step.role if step.type == "text" else step.type if step.role == "tool" else f"{step.role} {step.type}"
        blocks.append(f"[{label}]\n{step.text}")
    return "\n\n".join(blocks)


def _whole_sentences(before: str, removed: str) -> bool:
    """True if the removed text starts after a sentence or line ends and itself ends a sentence or line."""
    before, removed = before.rstrip(" "), removed.strip(" ")
    return (not before or before[-1] in ".!?\n") and removed[-1] in ".!?\n"
