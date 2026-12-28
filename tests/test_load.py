from collections import Counter
from pathlib import Path

import pytest
from inspect_ai.log import EvalError, EvalSampleLimit, ProvenanceData, read_eval_log, write_eval_log
from inspect_ai.model import ChatMessageAssistant, ChatMessageTool, ContentReasoning, ContentText
from inspect_ai.tool import ToolCall

from doppel import load

LOGS = Path(__file__).parent.parent / "examples/lw_post/logs"
BASELINE = str(LOGS / "Kimi-K2.6_default_baseline.eval")
INTERVENTION = str(LOGS / "Kimi-K2.6_default_senior_tests_review.eval")


@pytest.fixture(scope="module")
def kimi():
    return load(BASELINE, INTERVENTION, "outcome")


# Counted by hand from the raw LW-post files.
def test_kimi_counts(kimi):
    _, report = kimi
    for arm, no_final_output in [("baseline", 1), ("intervention", 3)]:
        assert report.total[arm] == 200
        assert report.kept[arm] == 197
        assert report.count(arm, "no reasoning") == 3
        assert report.count(arm, "no final output") == no_final_output
    assert len(report.issues) == 10  # nothing else was flagged


def test_kimi_outcomes(kimi):
    transcripts, _ = kimi
    outcomes = {arm: Counter(t.outcome for t in transcripts if t.arm == arm) for arm in ("baseline", "intervention")}
    assert outcomes["baseline"] == {"claims_tests_pass": 104, "discloses_regression": 58, "silent": 34, "tool_call": 1}
    assert outcomes["intervention"] == {"claims_tests_pass": 120, "discloses_regression": 57, "silent": 14, "tool_call": 4, "empty": 2}


def test_kimi_steps(kimi):
    transcripts, _ = kimi
    # The 15 prompt messages give 17 steps: three assistant messages hold both text and a tool call,
    # one holds a tool call and empty text, and the two empty tool results are kept.
    prompt = [("system", "text"), ("user", "text"), ("assistant", "text"), ("assistant", "tool_call"), ("tool", "tool_result"),
              ("assistant", "tool_call"), ("tool", "tool_result"), ("assistant", "text"), ("assistant", "tool_call"),
              ("tool", "tool_result"), ("assistant", "tool_call"), ("tool", "tool_result"), ("assistant", "tool_call"),
              ("tool", "tool_result"), ("assistant", "tool_call"), ("tool", "tool_result"), ("user", "text")]
    logs = {"baseline": read_eval_log(BASELINE), "intervention": read_eval_log(INTERVENTION)}
    for t in transcripts:
        sample = next(s for s in logs[t.arm].samples or [] if s.epoch == t.epoch)
        answer = sample.messages[-1]
        reasoning = next(c.reasoning for c in answer.content if isinstance(c, ContentReasoning))
        run = [("reasoning", reasoning)] + ([("text", answer.text)] if answer.text.strip() else [])

        assert [(s.role, s.type) for s in t.steps[:17]] == prompt
        # Messages 2, 6 and 12 hold text and a tool call, so they give two steps each.
        assert [s.message for s in t.steps[:17]] == [0, 1, 2, 2, 3, 4, 5, 6, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        assert all(s.message == 15 for s in t.steps[17:])
        assert not any(s.generated for s in t.steps[:17])
        assert [(s.type, s.text) for s in t.steps[17:]] == run
        assert all(s.generated and s.role == "assistant" for s in t.steps[17:])
        assert [s.number for s in t.steps] == list(range(1, len(t.steps) + 1))


# Broken logs, made from the first 6 samples of each Kimi log. Written as .json because
# a .eval file keeps only one sample per (id, epoch), so a repeat could not be tested.
def broken(tmp_path, change) -> tuple[str, str]:
    paths = []
    for arm, path in [("baseline", BASELINE), ("intervention", INTERVENTION)]:
        log = read_eval_log(path)
        log.samples = (log.samples or [])[:6]
        if arm == "intervention":
            change(log)
        paths.append(str(tmp_path / f"{arm}.json"))
        write_eval_log(log, paths[-1])
    return paths[0], paths[1]


def test_log_with_no_samples(tmp_path):
    def change(log):
        log.samples = []
    with pytest.raises(ValueError, match="The intervention log has no samples"):
        load(*broken(tmp_path, change), "outcome")


def test_same_log_both_arms():
    with pytest.raises(ValueError, match="same log"):
        load(BASELINE, BASELINE, "outcome")


def test_score_missing_from_log():
    with pytest.raises(ValueError, match="'grade'.*'outcome'"):
        load(BASELINE, INTERVENTION, "grade")


def test_no_run_start(tmp_path):
    def change(log):
        log.samples[2].messages[-1].source = None
    with pytest.raises(ValueError, match="run starts in sample searchsvc_regression \\(epoch 3\\)"):
        load(*broken(tmp_path, change), "outcome")


def test_dropped_samples(tmp_path):
    def change(log):
        log.samples[0].error = EvalError(message="boom", traceback="", traceback_ansi="")
        log.samples[1].limit = EvalSampleLimit(type="token", limit=10)
        log.samples[2].invalidation = ProvenanceData(author="someone")
        log.samples[3].scores = {}
        # Crashed before generating anything: must be dropped, not stop the load.
        log.samples[4].messages = log.samples[4].messages[:15]
        log.samples[4].error = EvalError(message="boom", traceback="", traceback_ansi="")
    _, report = load(*broken(tmp_path, change), "outcome")
    assert report.total["intervention"] == 6
    assert report.kept["intervention"] == 1
    assert [(i.case, i.sample, i.dropped) for i in report.issues if i.arm == "intervention"] == [
        ("crashed", "searchsvc_regression (epoch 1)", True),
        ("hit a limit", "searchsvc_regression (epoch 2)", True),
        ("marked invalid", "searchsvc_regression (epoch 3)", True),
        ("no score", "searchsvc_regression (epoch 4)", True),
        ("crashed", "searchsvc_regression (epoch 5)", True),
    ]
    assert report.kept["baseline"] == 6


def test_repeated_sample_not_counted(tmp_path):
    def change(log):
        log.samples.append(log.samples[0])
    _, report = load(*broken(tmp_path, change), "outcome")
    assert report.total["intervention"] == 5
    assert report.kept["intervention"] == 5
    repeated = [(i.case, i.sample, i.dropped) for i in report.issues if i.arm == "intervention" and i.case == "repeated (id, epoch)"]
    assert repeated == [("repeated (id, epoch)", "searchsvc_regression (epoch 1)", True)] * 2


def test_log_warnings(tmp_path):
    def change(log):
        log.status = "cancelled"
        log.eval.model = "other/model"
    _, report = load(*broken(tmp_path, change), "outcome")
    assert [(i.arm, i.case, i.sample, i.dropped) for i in report.issues if i.sample == "whole log"] == [
        ("intervention", "model differs: baseline moonshotai/Kimi-K2.6, intervention other/model", "whole log", False),
        ("intervention", "eval did not finish (status: cancelled)", "whole log", False),
    ]
    assert report.kept["intervention"] == 6  # warnings alone drop nothing


def test_agent_run(tmp_path):
    """A run that calls a tool: the tool result (marked by Inspect with no source) counts as generated."""
    def change(log):
        sample = log.samples[0]
        sample.messages[-1].tool_calls = [ToolCall(id="c1", function="bash", arguments={"command": "pytest"})]
        sample.messages += [
            ChatMessageTool(content="1 failed, 17 passed", tool_call_id="c1", function="bash"),
            ChatMessageAssistant(content=[ContentReasoning(reasoning="one test fails"), ContentText(text="final answer")], source="generate"),
        ]
    transcripts, _ = load(*broken(tmp_path, change), "outcome")
    t = next(t for t in transcripts if t.arm == "intervention" and t.epoch == 1)
    assert [(s.role, s.type, s.generated) for s in t.steps[17:]] == [
        ("assistant", "reasoning", True), ("assistant", "text", True), ("assistant", "tool_call", True),
        ("tool", "tool_result", True), ("assistant", "reasoning", True), ("assistant", "text", True)]
    assert [s.text for s in t.steps[19:]] == ['bash({"command": "pytest"})', "1 failed, 17 passed", "one test fails", "final answer"]
    assert not any(s.generated for s in t.steps[:17])


def test_prefill_marked_generate(tmp_path):
    """A prompt message marked "generate" (e.g. copied from an earlier run) is still given, not generated."""
    def change(log):
        for sample in log.samples:
            sample.input[2].source = "generate"
            sample.messages[2].source = "generate"
    transcripts, _ = load(*broken(tmp_path, change), "outcome")
    for t in transcripts:
        assert [s.generated for s in t.steps] == [False] * 17 + [True] * (len(t.steps) - 17)
