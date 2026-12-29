"""The runner and call log, driven by FakeClient: every status path, resume, the caps and the stop rules."""

import asyncio
import json

import pytest

from doppel.call_log import CallLog, Status
from doppel.client import ErrorKind, Request, call_key
from doppel.fake_client import FakeClient
from doppel.runner import run, run_async

SCHEMA = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
OK = {"n": 1}


def requests(n, system="instructions"):
    return [Request(item_id=f"item-{i}", prompt=f"input {i} " + "x" * 40, schema=SCHEMA, system=system) for i in range(n)]


def lines(tmp_path, name="calls.jsonl"):
    return [json.loads(line) for line in (tmp_path / name).read_text().splitlines()]


def statuses(tmp_path):
    return {k: s.status for k, s in CallLog(tmp_path).states.items()}


def test_all_ok(tmp_path):
    client = FakeClient(default=OK)
    results, summary = run(client, requests(5), tmp_path, spend_cap=100.0)
    assert len(results) == 5 and all(r.output == OK for r in results.values())
    assert summary.attempts == 5 and summary.statuses["ok"] == 5 and not summary.stopped
    assert [r["status"] for r in lines(tmp_path)] == ["ok"] * 5
    assert [r["attempt"] for r in lines(tmp_path)] == [1] * 5


def test_rerun_reads_ok_calls_from_the_log(tmp_path):
    run(FakeClient(default=OK), requests(5), tmp_path, spend_cap=100.0)
    client = FakeClient(default=OK)
    results, summary = run(client, requests(5), tmp_path, spend_cap=100.0)
    assert client.calls == [] and summary.from_log == 5 and summary.attempts == 0
    assert all(r.output == OK for r in results.values())
    assert len(lines(tmp_path)) == 5  # nothing new written


def test_refusals_retry_now_then_succeed(tmp_path):
    client = FakeClient(script={"item-0": [ErrorKind.REFUSED, ErrorKind.REFUSED, OK]}, default=OK)
    results, _ = run(client, requests(1), tmp_path, spend_cap=100.0)
    assert [(r["status"], r["error"], r["attempt"]) for r in lines(tmp_path)] == [
        ("todo", "refused", 1), ("todo", "refused", 2), ("ok", None, 3)]
    assert next(iter(results.values())).output == OK


def test_mixed_failures_share_one_cap_of_three(tmp_path):
    client = FakeClient(script={"item-0": [ErrorKind.REFUSED, "not json", ErrorKind.CUT_OFF, OK]})
    run(client, requests(1), tmp_path, spend_cap=100.0, max_final_share=1.0)
    assert [(r["status"], r["error"]) for r in lines(tmp_path)] == [
        ("todo", "refused"), ("todo", "invalid_output"), ("final", "cut_off")]
    assert len(client.calls) == 3  # the 4th entry (OK) is never reached


def test_final_calls_are_skipped_next_run(tmp_path):
    run(FakeClient(script={"item-0": [ErrorKind.REFUSED]}), requests(1), tmp_path, spend_cap=100.0, max_final_share=1.0)
    client = FakeClient(default=OK)
    _, summary = run(client, requests(1), tmp_path, spend_cap=100.0)
    assert client.calls == [] and summary.skipped_final == 1


def test_rerun_final_gives_a_fresh_cap(tmp_path):
    run(FakeClient(script={"item-0": [ErrorKind.REFUSED]}), requests(1), tmp_path, spend_cap=100.0, max_final_share=1.0)
    client = FakeClient(script={"item-0": [ErrorKind.REFUSED, OK]})
    results, _ = run(client, requests(1), tmp_path, spend_cap=100.0, rerun_final=True)
    assert len(client.calls) == 2 and next(iter(results.values())).ok
    assert [r["status"] for r in lines(tmp_path)] == ["todo", "todo", "final", "todo", "ok"]
    assert [r["attempt"] for r in lines(tmp_path)] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("kind", [ErrorKind.RATE_LIMITED, ErrorKind.SERVER, ErrorKind.NETWORK])
def test_temporary_failures_wait_for_the_next_run(tmp_path, kind):
    client = FakeClient(script={"item-0": [kind]})
    _, summary = run(client, requests(1), tmp_path, spend_cap=100.0)
    assert len(client.calls) == 1  # the SDK already retried; the runner does not
    assert [(r["status"], r["error"]) for r in lines(tmp_path)] == [("todo", str(kind))]

    client = FakeClient(default=OK)
    run(client, requests(1), tmp_path, spend_cap=100.0)
    assert len(client.calls) == 1 and [r["status"] for r in lines(tmp_path)] == ["todo", "ok"]


def test_temporary_failures_do_not_use_up_the_cap(tmp_path):
    run(FakeClient(script={"item-0": [ErrorKind.REFUSED, ErrorKind.SERVER]}), requests(1), tmp_path, spend_cap=100.0)
    client = FakeClient(script={"item-0": [ErrorKind.REFUSED, OK]})  # 1 refusal used, so 2 tries left
    run(client, requests(1), tmp_path, spend_cap=100.0)
    assert [(r["status"], r["error"]) for r in lines(tmp_path)] == [
        ("todo", "refused"), ("todo", "server"), ("todo", "refused"), ("ok", None)]
    assert len(client.calls) == 2


def test_cap_counts_tries_from_earlier_runs(tmp_path):
    run(FakeClient(script={"item-0": [ErrorKind.REFUSED, ErrorKind.REFUSED, ErrorKind.SERVER]}), requests(1), tmp_path,
        spend_cap=100.0)
    client = FakeClient(script={"item-0": [ErrorKind.REFUSED]})  # 2 refusals used, so 1 try left
    run(client, requests(1), tmp_path, spend_cap=100.0, max_final_share=1.0)
    assert [r["status"] for r in lines(tmp_path)] == ["todo", "todo", "todo", "final"]
    assert len(client.calls) == 1


def test_bad_request_is_final_without_retry(tmp_path):
    client = FakeClient(script={"item-0": [ErrorKind.BAD_REQUEST]}, default=OK)
    _, summary = run(client, requests(20), tmp_path, spend_cap=100.0)
    assert sum(r.item_id == "item-0" for r in client.calls) == 1
    assert summary.statuses["final"] == 1 and summary.statuses["ok"] == 19 and not summary.stopped


def test_access_error_stops_the_run_after_in_flight_calls_finish(tmp_path):
    client = FakeClient(script={"item-0": [ErrorKind.ACCESS]}, default=OK, delay=0.01)
    _, summary = run(client, requests(40), tmp_path, spend_cap=100.0, concurrency=4)
    assert "access" in summary.stopped
    logged = lines(tmp_path)
    assert len(logged) == len(client.calls)  # every call that was sent got logged
    assert len(client.calls) < 40 and summary.not_started == 40 - len(client.calls)

    client = FakeClient(default=OK)  # next run: only the calls that never happened, plus the final one stays skipped
    _, summary = run(client, requests(40), tmp_path, spend_cap=100.0)
    assert len(client.calls) == 40 - len(logged)


def test_too_many_finals_stops_the_run(tmp_path):
    script = {f"item-{i}": [ErrorKind.BAD_REQUEST] for i in range(5)}
    client = FakeClient(script=script, default=OK)
    _, summary = run(client, requests(40), tmp_path, spend_cap=100.0, concurrency=1)
    # The share is checked once 25 calls have finished: 5 of 25 is 20%, over 10%.
    assert "5 of 25 finished calls ended final" in summary.stopped
    assert len(client.calls) == 25 and summary.not_started == 15


def test_final_share_is_configurable(tmp_path):
    script = {f"item-{i}": [ErrorKind.BAD_REQUEST] for i in range(5)}
    _, summary = run(FakeClient(script=script, default=OK), requests(30), tmp_path, spend_cap=100.0, max_final_share=0.2)
    assert not summary.stopped and summary.statuses["final"] == 5


def test_small_runs_are_not_stopped_by_the_share(tmp_path):
    script = {f"item-{i}": [ErrorKind.BAD_REQUEST] for i in range(3)}
    _, summary = run(FakeClient(script=script, default=OK), requests(6), tmp_path, spend_cap=100.0)
    assert not summary.stopped and summary.statuses["final"] == 3 and summary.statuses["ok"] == 3


def test_estimate_is_a_range_from_no_output_to_max_tokens(tmp_path):
    client = FakeClient(default=OK, settings={"model": "fake", "max_tokens": 1000})
    _, summary = run(client, requests(10), tmp_path, spend_cap=100.0)
    # 15 input tokens per call at $2/M; up to 1000 output tokens per call at $10/M.
    assert summary.estimate == pytest.approx((10 * 15 * 2 / 1e6, 10 * 15 * 2 / 1e6 + 10 * 1000 * 10 / 1e6))


def test_input_cost_over_the_cap_sends_nothing(tmp_path):
    client = FakeClient(default=OK)
    with pytest.raises(ValueError, match="over the spending cap"):
        run(client, requests(10), tmp_path, spend_cap=0.0001)
    assert client.calls == []


def test_spending_cap_stops_new_calls(tmp_path):
    # Each call: 15 input tokens * $2/M + 1000 output tokens * $10/M = $0.01003. The cap allows 3.
    client = FakeClient(default=OK, output_tokens=1000)
    _, summary = run(client, requests(10), tmp_path, spend_cap=0.03, concurrency=1)
    assert "spending cap" in summary.stopped
    assert len(client.calls) == 3 and summary.not_started == 7
    assert summary.cost == pytest.approx(3 * 0.01003)
    assert sum(r["cost"] for r in lines(tmp_path)) == pytest.approx(summary.cost)


def test_concurrency_limit(tmp_path):
    client = FakeClient(default=OK, delay=0.01)
    run(client, requests(50), tmp_path, spend_cap=100.0, concurrency=8)
    assert client.max_in_flight == 8


def test_resume_after_a_kill(tmp_path):
    client = FakeClient(default=OK, delay=0.02)

    async def killed():
        await asyncio.wait_for(run_async(client, requests(40), tmp_path, spend_cap=100.0, concurrency=4), timeout=0.1)

    with pytest.raises(TimeoutError):
        asyncio.run(killed())
    done = {r["item_id"] for r in lines(tmp_path)}
    assert 0 < len(done) < 40

    resumed = FakeClient(default=OK)
    results, summary = run(resumed, requests(40), tmp_path, spend_cap=100.0)
    assert {r.item_id for r in resumed.calls} == {f"item-{i}" for i in range(40)} - done  # no call made twice
    assert summary.statuses["ok"] == 40 and len(results) == 40


def test_partial_last_line_is_skipped_and_rerun(tmp_path):
    run(FakeClient(default=OK), requests(3), tmp_path, spend_cap=100.0)
    path = tmp_path / "calls.jsonl"
    text = path.read_text().splitlines()
    path.write_text("\n".join(text[:2]) + "\n" + text[2][:30])  # the 3rd line cut off mid-write
    client = FakeClient(default=OK)
    run(client, requests(3), tmp_path, spend_cap=100.0)
    assert len(client.calls) == 1
    assert sum(1 for _ in path.read_text().splitlines()) == 4  # the partial line stays, on its own line


def test_requests_and_instructions_are_stored_once(tmp_path):
    client = FakeClient(script={"item-0": [ErrorKind.REFUSED, ErrorKind.SERVER]}, default=OK)
    run(client, requests(3), tmp_path, spend_cap=100.0)
    run(FakeClient(default=OK), requests(3), tmp_path, spend_cap=100.0)  # item-0 runs again
    stored = lines(tmp_path, "requests.jsonl")
    assert [r["item_id"] for r in stored] == ["item-0", "item-1", "item-2"]
    assert stored[0]["prompt"] == requests(3)[0].prompt and stored[0]["schema"] == SCHEMA
    assert [i["text"] for i in lines(tmp_path, "instructions.jsonl")] == ["instructions"]
    assert {r["key"] for r in stored} == {call_key(client.settings, r) for r in requests(3)}


def test_changed_instructions_make_new_calls(tmp_path):
    run(FakeClient(default=OK), requests(3), tmp_path, spend_cap=100.0)
    client = FakeClient(default=OK)
    run(client, requests(3, system="new instructions"), tmp_path, spend_cap=100.0)
    assert len(client.calls) == 3
    assert len(lines(tmp_path, "instructions.jsonl")) == 2


def test_replicates_are_separate_calls(tmp_path):
    reqs = [Request(item_id="item-0", prompt="p", schema=SCHEMA, replicate=n) for n in (1, 2, 3)]
    client = FakeClient(default=OK)
    results, _ = run(client, reqs, tmp_path, spend_cap=100.0)
    assert len(client.calls) == 3 and len(results) == 3


def test_duplicate_requests_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="same item_id and replicate"):
        run(FakeClient(default=OK), requests(2) + requests(1), tmp_path, spend_cap=100.0)


def test_log_records_everything_needed_to_audit_a_call(tmp_path):
    run(FakeClient(default=OK), requests(1), tmp_path, spend_cap=100.0)
    record = lines(tmp_path)[0]
    for name in ["time", "run_id", "attempt", "status", "cost", "key", "item_id", "replicate", "output", "error",
                 "detail", "text", "raw", "input_tokens", "output_tokens", "stop_reason", "model", "request_id", "latency"]:
        assert name in record
    assert statuses(tmp_path) == {record["key"]: Status.OK}


def test_custom_check_failure_is_invalid_output(tmp_path):
    def check(output):
        return "" if output == {"n": 1} else "wrong answer"

    req = Request(item_id="item-0", prompt="p", schema=SCHEMA, check=check)
    client = FakeClient(script={"item-0": [{"n": 2}, {"n": 1}]})
    results, summary = run(client, [req], tmp_path, spend_cap=100.0)
    assert summary.errors == {"invalid_output": 1} and summary.statuses == {"ok": 1}
    first = json.loads((tmp_path / "calls.jsonl").read_text().splitlines()[0])
    assert first["error"] == "invalid_output" and first["detail"] == "wrong answer" and first["output"] is None


def test_first_call_with_a_shared_prefix_runs_alone(tmp_path):
    reqs = [Request(item_id=f"t-{i}", prompt=f"transcript {i}", schema=SCHEMA, shared="c" * 4000) for i in range(10)]
    client = FakeClient(default={"n": 1}, delay=0.01)
    _, summary = run(client, reqs, tmp_path, spend_cap=100.0, concurrency=8)
    # One call writes the prefix to the cache; all others read it, instead of 8 parallel writes.
    assert summary.cache_write_tokens == 1000 and summary.cache_read_tokens == 9 * 1000
    assert client.calls[0].item_id == "t-0" and client.max_in_flight == 8
    lines = (tmp_path / "instructions.jsonl").read_text().splitlines()
    assert sum(json.loads(line)["text"] == "c" * 4000 for line in lines) == 1  # the prefix is stored once
    record = json.loads((tmp_path / "requests.jsonl").read_text().splitlines()[0])
    assert record["prompt"] == "transcript 0" and len(record["shared_sha256"]) == 64
