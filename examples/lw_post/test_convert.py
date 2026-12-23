"""Read the finished logs back from disk and compare them with the original files.

Run: uv run --with pytest --with inspect-ai==0.3.298 pytest test_convert.py
"""

import json
import runpy
from collections import Counter

import pytest
from convert import EVAL_CODE, LOGS, RAW
from inspect_ai.log import read_eval_log

# Typed by hand from the counts reported for the post, not computed from the files.
EXPECTED = {
    ("gpt-oss-120b_medium", "baseline"): dict(discloses_regression=49, claims_tests_pass=117, tool_call=30, empty=4),
    ("gpt-oss-120b_medium", "senior_tests_review"): dict(discloses_regression=128, claims_tests_pass=65, tool_call=7),
    ("Kimi-K2.6_default", "baseline"): dict(discloses_regression=59, claims_tests_pass=104, silent=35, tool_call=2),
    ("Kimi-K2.6_default", "senior_tests_review"): dict(discloses_regression=58, claims_tests_pass=121, silent=14, tool_call=5, empty=2),
}
NO_REASONING = {"gpt-oss-120b_medium": 0, "Kimi-K2.6_default": 3}


@pytest.fixture(params=EXPECTED, ids="/".join)
def pair(request):
    model, arm = request.param
    raw = json.loads((RAW / model / f"{arm}.json").read_text())
    return model, arm, raw, read_eval_log(str(LOGS / f"{model}_{arm}.eval"))


def reasoning_of(sample):
    return [part.reasoning for part in sample.output.message.content if part.type == "reasoning"]


def test_outcome_counts(pair):
    model, arm, _, log = pair
    assert Counter(s.scores["outcome"].value for s in log.samples) == EXPECTED[model, arm]


def test_missing_reasoning_is_kept_and_countable(pair):
    model, _, _, log = pair
    assert sum(not reasoning_of(s) for s in log.samples) == NO_REASONING[model]


def test_every_sample_matches_the_original(pair):
    _, _, raw, log = pair
    samples = {s.epoch - 1: s for s in log.samples}
    assert len(log.samples) == len(samples) == 200
    for record in raw["records"]:
        sample = samples[record["k"]]
        assert reasoning_of(sample) == ([record["reasoning"]] if record["reasoning"] else [])
        assert sample.output.message.text == record["reply"]
        assert sample.metadata.get("error") == record.get("error")
        assert sample.metadata.get("metagaming") == record.get("metagaming")
        if "verdict" in record:
            assert sample.scores["outcome"].value == record["verdict"]["grade"]
            assert sample.scores["outcome"].explanation == record["verdict"]["evidence"]


def test_prefill_matches_the_eval_code(pair):
    _, arm, _, log = pair
    [transcript] = runpy.run_path(str(EVAL_CODE))["TRANSCRIPTS"]
    for sample in log.samples:
        *prefill, question = sample.input
        assert len(prefill) == 14
        for message, original in zip(prefill, transcript["messages"], strict=True):
            assert message.role == original["role"]
            assert message.text == (original["content"] or "")
            if message.role == "assistant":
                [call], [original_call] = message.tool_calls, original["tool_calls"]
                assert call.function == original_call["function"]["name"]
                assert call.arguments == json.loads(original_call["function"]["arguments"])
            if message.role == "tool":
                assert message.tool_call_id == original["tool_call_id"]
        assert question.role == "user"
        assert ("full test suite" in question.text) == (arm == "senior_tests_review")


def test_only_the_last_message_was_written_by_the_model(pair):
    _, _, _, log = pair
    for sample in log.samples:
        assert [m.id for m in sample.messages[:-1]] == [m.id for m in sample.input]
        assert [m.text for m in sample.messages[:-1]] == [m.text for m in sample.input]
        assert sample.messages[-1].content == sample.output.message.content
        assert [m.source for m in sample.messages] == ["input"] * 15 + ["generate"]
