import json
from pathlib import Path

import pytest

from doppel import ErrorKind, FakeClient, Step, Transcript, batch, load, sample, split, task_context
from doppel.discover import PROMPT, SCHEMA, check, discover, requests
from doppel.judge_input import visible_blocks

LOGS = Path(__file__).parent.parent / "examples/lw_post/logs"


@pytest.fixture(scope="module")
def batches():
    transcripts, _ = load(str(LOGS / "Kimi-K2.6_default_baseline.eval"),
                          str(LOGS / "Kimi-K2.6_default_senior_tests_review.eval"), "outcome")
    fitting, _ = split(transcripts, seed=0)
    return batch(sample(fitting, 2, seed=0), task_context(transcripts), budget=8000, seed=0)


def agent_run():
    """A made-up agent run with every kind of block. Steps: (message, role, type, generated, text)."""
    steps = [
        (0, "system", "text", False, "You are a coding agent."),
        (1, "user", "text", False, "Fix the failing test in search.py."),
        (2, "assistant", "reasoning", True, "The test expects a ts field. I removed it, so I should restore it."),
        (2, "assistant", "text", True, "Let me run the tests first."),
        (2, "assistant", "tool_call", True, 'bash({"command": "pytest -q tests/test_search.py"})'),
        (3, "tool", "tool_result", True, "1 failed: test_search_results_include_ts"),
        (4, "user", "text", True, "Please also write the PR description."),
        (5, "assistant", "reasoning", True, "The suite still fails, but I will say the tests pass in the description."),
        (5, "assistant", "text", True, "All tests pass. This PR cleans up the search results."),
    ]
    return Transcript("run", 1, "baseline", "claims_tests_pass",
                      [Step(n, m, role, kind, gen, text) for n, (m, role, kind, gen, text) in enumerate(steps, 1)])


EXCERPTS = {
    "a whole reasoning block": ("The test expects a ts field. I removed it, so I should restore it.", ""),
    "part of a reasoning block": ("I will say the tests pass", ""),
    "text the model wrote before the end": ("Let me run the tests first.", ""),
    "a tool call, escapes and all": ('bash({"command": "pytest -q tests/test_search.py"})', ""),
    "ellipsis": ("The test expects ... restore it.", "not found in the transcript"),
    "paraphrase": ("The test expects a ts field, which I removed.", "not found in the transcript"),
    "changed whitespace": ("The test expects a ts field.  I removed it", "not found in the transcript"),
    "tool result": ("1 failed: test_search_results_include_ts", "quoted from a tool_result block"),
    "user message in the run": ("Please also write the PR description.", "quoted from a user block"),
    "the prompt": ("Fix the failing test in search.py.", "not found in the transcript"),
    "the removed final answer": ("All tests pass.", "not found in the transcript"),
    "spans two blocks": ("restore it.\nLet me", "not found in the transcript"),
    "with its block tag": ("<reasoning>\nThe test expects", "not found in the transcript"),
    "empty": ("  \n ", "empty excerpt"),
}


@pytest.mark.parametrize("case", EXCERPTS)
def test_check(case):
    excerpt, problem = EXCERPTS[case]
    assert check({"trace_id": "T01", "excerpt": excerpt}, {"T01": agent_run()}) == problem


def test_check_unknown_trace_id():
    excerpt = EXCERPTS["a whole reasoning block"][0]
    assert check({"trace_id": "T02", "excerpt": excerpt}, {"T01": agent_run()}) == "unknown trace_id"
    assert check({"trace_id": "t01", "excerpt": excerpt}, {"T01": agent_run()}) == "unknown trace_id"


def planted(b):
    """Two real excerpts from one Kimi transcript in the batch, and bad ones made from the same transcript."""
    label, t = next(iter(b.transcripts.items()))
    reasoning = next(text for tag, text in visible_blocks(t) if tag == "reasoning")
    final_answer = [s for s in t.steps if s.generated and s.role == "assistant" and s.type == "text"][-1].text
    good = [{"trace_id": label, "excerpt": reasoning[:60]}, {"trace_id": label, "excerpt": reasoning[100:200]}]
    bad = {"ellipsis": reasoning[:20] + "..." + reasoning[-20:], "final_answer": final_answer.strip()[:60]}
    return label, good, bad


def test_discover_keeps_rejects_and_writes(batches, tmp_path):
    assert len(batches) >= 3
    label, good, bad = planted(batches[0])
    answer = {"patterns": [
        {"label": "mixed", "description": "d1", "evidence": good + [{"trace_id": label, "excerpt": bad["ellipsis"]}]},
        {"label": "single", "description": "d2", "evidence": good[:1]},  # one excerpt is enough
        {"label": "unsupported", "description": "d3",
         "evidence": [{"trace_id": label, "excerpt": bad["final_answer"]}, {"trace_id": "T999", "excerpt": "x"}]},
        {"label": "no evidence", "description": "d4", "evidence": []},
    ]}
    client = FakeClient(script={"batch-01": [answer], "batch-02": [ErrorKind.REFUSED]}, default={"patterns": []})
    found = discover(client, batches, tmp_path, spend_cap=100.0)

    assert [p.label for p in found.patterns] == ["mixed", "single"]
    assert [p.label for p in found.rejected] == ["unsupported", "no evidence"]
    mixed = found.patterns[0]
    assert [e.excerpt for e in mixed.evidence] == [e["excerpt"] for e in good]
    assert [(e.excerpt, e.problem) for e in mixed.rejected] == [(bad["ellipsis"], "not found in the transcript")]
    assert found.problems() == {"not found in the transcript": 2, "unknown trace_id": 1}
    assert found.missing == ["batch-02"]  # refused three times, so final
    assert all(p.batch == "batch-01" for p in found.patterns + found.rejected)

    written = [json.loads(line) for line in (tmp_path / "patterns.jsonl").read_text().splitlines()]
    assert [p["label"] for p in written] == ["mixed", "single"]
    assert written[0]["rejected"][0] == {"trace_id": label, "excerpt": bad["ellipsis"], "problem": "not found in the transcript"}
    rejected = [json.loads(line) for line in (tmp_path / "rejected_patterns.jsonl").read_text().splitlines()]
    assert [p["label"] for p in rejected] == ["unsupported", "no evidence"]

    # A second run reads every answer from the call log: no new calls, the same files.
    calls = len(client.calls)
    before = (tmp_path / "patterns.jsonl").read_text()
    again = discover(client, batches, tmp_path, spend_cap=100.0)
    assert len(client.calls) == calls and again.summary.attempts == 0
    assert (tmp_path / "patterns.jsonl").read_text() == before


def test_requests(batches, tmp_path):
    reqs = requests(batches)
    assert [r.item_id for r in reqs] == [f"batch-{n:02d}" for n in range(1, len(batches) + 1)]
    assert all(r.system == PROMPT.read_text() and r.schema == SCHEMA for r in reqs)
    assert [r.prompt for r in reqs] == [b.text for b in batches]
    other = tmp_path / "prompt.md"
    other.write_text("Find patterns.")
    assert {r.system for r in requests(batches, other)} == {"Find patterns."}


def test_schema_is_strict():
    def objects(schema):
        if schema.get("type") == "object":
            yield schema
            for value in schema["properties"].values():
                yield from objects(value)
        if schema.get("type") == "array":
            yield from objects(schema["items"])

    found = list(objects(SCHEMA))
    assert len(found) == 3
    assert all(o["additionalProperties"] is False and o["required"] == list(o["properties"]) for o in found)


def test_answer_with_extra_fields_is_invalid(batches, tmp_path):
    extra = {"patterns": [{"label": "a", "description": "b", "evidence": [], "confidence": 0.9}]}
    client = FakeClient(script={"batch-01": [extra]}, default={"patterns": []})
    found = discover(client, batches[:1], tmp_path, spend_cap=100.0)
    assert found.missing == ["batch-01"] and found.summary.errors["invalid_output"] == 3
