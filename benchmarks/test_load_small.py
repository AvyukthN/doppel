"""A small version of the load test, run in CI: 500 calls, injected failures, one hard kill, resumed to the end.

Faults are 4x the real-world rates (about 46% of attempts fail) so that every rule, including the shared cap of 3,
is hit many times in only 500 items."""

from faults import Status, expected_status
from load_test import faults_and_kills


def test_faults_and_a_kill(tmp_path):
    result = faults_and_kills(500, seed=1, kills=(0.5,), log_dir=tmp_path, fault_scale=4.0)
    counts = result["counts"]
    assert counts["duplicate_ok"] == 0  # nothing that already succeeded was paid for again
    assert counts["lost"] == 0  # every call ended ok or final
    assert counts["wrong_status"] == 0  # every call's status follows the rules for what the client returned
    assert counts["ok"] + counts["final"] == 500
    assert 0 <= counts["resent_in_flight"] <= 8  # at most the calls in flight at the kill
    assert counts["sends"] == counts["logged_attempts"] + counts["resent_in_flight"]
    assert result["runs"] >= 2
    assert counts["final"] > 10  # the rules that end in final were really exercised


def test_expected_status_rules():
    assert expected_status([None]) is Status.OK
    assert expected_status(["rate_limited"]) is Status.TODO
    assert expected_status(["refused", "server", "invalid_output", None]) is Status.OK
    assert expected_status(["refused", "server", "invalid_output", "cut_off"]) is Status.FINAL
    assert expected_status(["bad_request"]) is Status.FINAL
