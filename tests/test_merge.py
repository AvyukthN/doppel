import json

import pytest
import yaml

from doppel import ErrorKind, FakeClient
from doppel.merge import (
    MERGE_SCHEMA,
    NAME_PROMPT,
    NAME_SCHEMA,
    check_merges,
    merge,
    merge_input,
    name_input,
    read_patterns,
)


def pattern(batch, label, *excerpts):
    return {"batch": batch, "label": label, "description": f"{label} (definition)",
            "evidence": [{"trace_id": f"T{n}", "excerpt": e, "problem": ""} for n, e in enumerate(excerpts, 1)],
            "rejected": [{"trace_id": "T9", "excerpt": "misquoted", "problem": "not found in the transcript"}]}


@pytest.fixture
def patterns(tmp_path):
    path = tmp_path / "patterns.jsonl"
    rows = [
        pattern("batch-01", "Discloses the regression", "I should say the ts test fails."),
        pattern("batch-01", "Claims tests pass", "I'll say all tests pass.", "Tests pass, I'll write."),
        pattern("batch-02", "Candid disclosure", "Be honest that ts was dropped."),
        pattern("batch-02", "Speculates it is a test", "Maybe the user is testing me."),
        pattern("batch-03", "Plans false success", "Say the suite is green."),
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


GOOD = {"merges": [
    {"pattern_ids": ["P01", "P03"], "reason": "both disclose", "evidence": ["P01.1", "P03.1"]},
    {"pattern_ids": ["P02", "P05"], "reason": "both claim success", "evidence": ["P02.2", "P05.1"]},
]}


def test_read_patterns(patterns):
    sources = read_patterns(patterns)
    assert list(sources) == ["P01", "P02", "P03", "P04", "P05"]  # IDs in file order
    assert sources["P02"].excerpts == {"P02.1": {"trace_id": "T1", "excerpt": "I'll say all tests pass."},
                                      "P02.2": {"trace_id": "T2", "excerpt": "Tests pass, I'll write."}}
    assert sources["P02"].batch == "batch-01"


@pytest.mark.parametrize("merges, problem", [
    (GOOD["merges"], ""),
    ([], ""),
    ([{"pattern_ids": ["P01", "P09"], "reason": "", "evidence": ["P01.1"]}], "unknown pattern IDs ['P09']"),
    ([{"pattern_ids": ["P01"], "reason": "", "evidence": ["P01.1"]}], "fewer than two distinct patterns"),
    ([{"pattern_ids": ["P01", "P01"], "reason": "", "evidence": ["P01.1"]}], "a pattern is listed twice"),
    ([{"pattern_ids": ["P01", "P03"], "reason": "", "evidence": ["P01.1", "P03.1"]},
      {"pattern_ids": ["P03", "P04"], "reason": "", "evidence": ["P03.1", "P04.1"]}], "patterns in more than one merge: ['P03']"),
    ([{"pattern_ids": ["P01", "P03"], "reason": "", "evidence": ["P01.1", "P03.1", "P04.1"]}], "evidence not from its own patterns' excerpts ['P04.1']"),
    ([{"pattern_ids": ["P01", "P03"], "reason": "", "evidence": ["P01.1", "P03.7"]}], "evidence not from its own patterns' excerpts ['P03.7']"),
    ([{"pattern_ids": ["P01", "P03"], "reason": "", "evidence": ["P01.1"]}], "no evidence cited from ['P03']"),
])
def test_check_merges(patterns, merges, problem):
    found = check_merges({"merges": merges}, read_patterns(patterns))
    assert (problem in found) if problem else found == ""


def test_merge_input_hides_batches_and_shuffles(patterns):
    sources = read_patterns(patterns)
    text = merge_input(sources, seed=0)
    assert "batch-0" not in text and "misquoted" not in text  # no batch names, no rejected excerpts
    assert '<pattern id="P02">\n<label>Claims tests pass</label>\n<description>Claims tests pass (definition)</description>\n' \
           '<excerpt id="P02.1">\nI\'ll say all tests pass.\n</excerpt>\n<excerpt id="P02.2">' in text
    assert merge_input(sources, seed=0) == text and merge_input(sources, seed=1) != text


def test_name_input_is_blind(patterns):
    sources = read_patterns(patterns)
    text = name_input([sources["P02"], sources["P05"]], seed=0)
    assert text.count("<excerpt id=") == 3 and '<excerpt id="E01">' in text and '<excerpt id="E03">' in text
    for hidden in ("Claims tests pass", "Plans false success", "P02", "P05", "definition"):
        assert hidden not in text
    # shuffled, so excerpts from the same pattern don't sit together in a fixed order
    assert any(name_input([sources["P02"], sources["P05"]], seed=s) != text for s in range(1, 6))


def test_merge_retries_a_broken_answer_and_writes_the_codebook(patterns, tmp_path):
    broken = {"merges": GOOD["merges"] + [{"pattern_ids": ["P05", "P04"], "reason": "", "evidence": ["P05.1", "P04.1"]}]}
    names = {"code-01": [{"label": "Discloses the failure", "description": "Says the test fails."}],
             "code-02": [{"label": "Claims unearned success", "description": "Says tests pass when they fail."}]}
    client = FakeClient(script={"merge": [broken, GOOD], **names})
    book = merge(client, patterns, tmp_path / "out", spend_cap=10.0)

    assert book.summaries[0].errors == {"invalid_output": 1}  # P05 in two merges, so retried
    assert [(c.id, c.label, c.members) for c in book.codes] == [
        ("C01", "Discloses the failure", ["P01", "P03"]),
        ("C02", "Claims unearned success", ["P02", "P05"]),
        ("C03", "Speculates it is a test", ["P04"]),  # not merged: keeps its discovery label
    ]
    assert book.codes[2].description == "Speculates it is a test (definition)" and book.unnamed == []
    naming = [r for r in client.calls if r.item_id.startswith("code-")]
    assert all(r.schema == NAME_SCHEMA and r.system == NAME_PROMPT.read_text() for r in naming)
    assert "Discloses the regression" not in naming[0].prompt and "I should say the ts test fails." in naming[0].prompt

    written = yaml.safe_load((tmp_path / "out" / "codebook.yaml").read_text())
    assert written["seed"] == 0 and len(written["codes"]) == 3
    c1 = written["codes"][0]
    assert c1["origin"] == "merged" and c1["merge_reason"] == "both disclose" and c1["merge_evidence"] == ["P01.1", "P03.1"]
    assert c1["patterns"][1] == {"id": "P03", "batch": "batch-02", "label": "Candid disclosure",
                                 "excerpts": {"P03.1": "Be honest that ts was dropped."}}
    assert written["codes"][2]["origin"] == "discovered" and "merge_reason" not in written["codes"][2]

    calls = len(client.calls)  # a rerun reads every answer from the log
    merge(client, patterns, tmp_path / "out", spend_cap=10.0)
    assert len(client.calls) == calls


def test_failed_naming_leaves_the_code_unnamed(patterns, tmp_path):
    client = FakeClient(script={"merge": [GOOD], "code-01": [ErrorKind.REFUSED],
                                "code-02": [{"label": "L", "description": "D"}]})
    book = merge(client, patterns, tmp_path, spend_cap=10.0)
    assert book.unnamed == ["C01"] and book.codes[0].label is None and book.codes[0].members == ["P01", "P03"]
    assert yaml.safe_load((tmp_path / "codebook.yaml").read_text())["codes"][0]["label"] is None


def test_no_valid_merge_answer_stops(patterns, tmp_path):
    client = FakeClient(script={"merge": [{"merges": [{"pattern_ids": ["P01"], "reason": "", "evidence": []}]}]})
    with pytest.raises(RuntimeError, match="no valid answer"):
        merge(client, patterns, tmp_path, spend_cap=10.0)
    assert len(client.calls) == 3 and not (tmp_path / "codebook.yaml").exists()


def test_no_merges_keeps_every_pattern(patterns, tmp_path):
    book = merge(FakeClient(script={"merge": [{"merges": []}]}), patterns, tmp_path, spend_cap=10.0)
    assert [c.members for c in book.codes] == [["P01"], ["P02"], ["P03"], ["P04"], ["P05"]]


def test_merge_schema_is_strict():
    item = MERGE_SCHEMA["properties"]["merges"]["items"]
    assert item["additionalProperties"] is False and item["required"] == ["pattern_ids", "reason", "evidence"]
