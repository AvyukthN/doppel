"""AnthropicClient against a fake HTTP server (the real SDK, no network, no cost), plus the call key and FakeClient."""

import asyncio
import hashlib
import json

import anthropic
import httpx2
import pytest

from doppel.client import PRICES, AnthropicClient, ErrorKind, Request, Result, call_key, cost
from doppel.fake_client import FakeClient

SCHEMA = {
    "type": "object",
    "properties": {"patterns": {"type": "array", "items": {"type": "string"}}},
    "required": ["patterns"],
    "additionalProperties": False,
}
REQUEST = Request(item_id="batch-1", prompt="Read these transcripts.", schema=SCHEMA, system="You are a judge.")


def message(text='{"patterns": ["a", "b"]}', stop_reason="end_turn", earlier=()):
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-6",
        "content": [*({"type": "text", "text": t} for t in earlier), {"type": "text", "text": text}],
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 30},
    }


def fake_server(respond, max_retries=4):
    """A client whose HTTP calls go to `respond(request)`. Returns (client, list of requests the server saw)."""
    seen = []

    def handler(request):
        seen.append(request)
        return respond(request)

    sdk = anthropic.AsyncAnthropic(
        api_key="test-key",
        max_retries=max_retries,
        http_client=anthropic.DefaultAsyncHttpxClient(transport=httpx2.MockTransport(handler)),
    )
    return AnthropicClient(sdk=sdk), seen


def status(code):
    # retry-after-ms keeps the SDK's backoff short so the test is fast
    body = {"type": "error", "error": {"type": "some_error", "message": f"status {code}"}}
    return lambda request: httpx2.Response(code, json=body, headers={"retry-after-ms": "1", "request-id": "req_err"})


def ok(text='{"patterns": ["a", "b"]}', stop_reason="end_turn", earlier=()):
    body = message(text, stop_reason, earlier)
    return lambda request: httpx2.Response(200, json=body, headers={"request-id": "req_1"})


def test_reads_the_last_text_block():
    client, _ = fake_server(ok(earlier=["Let me look at the batch."]))
    result = asyncio.run(client.call(REQUEST))
    assert result.output == {"patterns": ["a", "b"]}


def test_success_fills_every_field():
    client, seen = fake_server(ok())
    result = asyncio.run(client.call(REQUEST))
    assert result.ok and result.error is None
    assert result.output == {"patterns": ["a", "b"]}
    assert result.text == '{"patterns": ["a", "b"]}'
    assert (result.input_tokens, result.output_tokens) == (120, 30)
    assert (result.stop_reason, result.model, result.request_id) == ("end_turn", "claude-sonnet-5-6", "req_1")
    assert result.raw is not None and result.raw["id"] == "msg_1"
    assert result.key == call_key(client.settings, REQUEST)
    assert (result.item_id, result.replicate) == ("batch-1", 1)
    assert result.latency >= 0

    sent = json.loads(seen[0].content)
    assert sent["model"] == "claude-sonnet-5-6"
    assert sent["max_tokens"] == 16000
    assert sent["system"] == "You are a judge."
    assert sent["messages"] == [{"role": "user", "content": "Read these transcripts."}]
    assert sent["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": SCHEMA}}


@pytest.mark.parametrize(
    "code, kind, attempts",
    [
        (429, ErrorKind.RATE_LIMITED, 5),  # 1 try + 4 SDK retries
        (500, ErrorKind.SERVER, 5),
        (529, ErrorKind.SERVER, 5),
        (408, ErrorKind.SERVER, 5),
        (409, ErrorKind.SERVER, 5),
        (400, ErrorKind.BAD_REQUEST, 1),  # never retried
        (413, ErrorKind.BAD_REQUEST, 1),
        (401, ErrorKind.ACCESS, 1),
        (402, ErrorKind.ACCESS, 1),
        (403, ErrorKind.ACCESS, 1),
        (404, ErrorKind.ACCESS, 1),
    ],
)
def test_http_errors(code, kind, attempts):
    client, seen = fake_server(status(code))
    result = asyncio.run(client.call(REQUEST))
    assert result.error is kind
    assert len(seen) == attempts
    assert result.detail.startswith(f"HTTP {code}")
    assert result.request_id == "req_err"
    assert result.output is None


def test_error_kind_rules():
    assert [k for k in ErrorKind if k.temporary] == [ErrorKind.RATE_LIMITED, ErrorKind.SERVER, ErrorKind.NETWORK]
    assert [k for k in ErrorKind if k.runner_retries] == [ErrorKind.REFUSED, ErrorKind.CUT_OFF, ErrorKind.INVALID_OUTPUT]
    assert [k for k in ErrorKind if k.stops_run] == [ErrorKind.ACCESS]


def test_recovers_after_rate_limits():
    responses = [status(429), status(429), ok()]
    client, seen = fake_server(lambda request: responses[len(seen) - 1](request))
    result = asyncio.run(client.call(REQUEST))
    assert result.ok and len(seen) == 3


@pytest.mark.parametrize("error", [httpx2.ConnectError("refused"), httpx2.ReadTimeout("too slow")])
def test_network_errors(error):
    def fail(request):
        raise error

    client, seen = fake_server(fail, max_retries=1)  # one retry keeps the SDK's backoff short
    result = asyncio.run(client.call(REQUEST))
    assert result.error is ErrorKind.NETWORK
    assert len(seen) == 2


def test_default_retries_and_timeout():
    client = AnthropicClient()
    assert client.sdk is not None
    assert (client.sdk.max_retries, client.sdk.timeout) == (4, 300.0)


@pytest.mark.parametrize(
    "stop_reason, kind",
    [("refusal", ErrorKind.REFUSED), ("max_tokens", ErrorKind.CUT_OFF), ("schema_enforcement_failed", ErrorKind.INVALID_OUTPUT)],
)
def test_stop_reasons(stop_reason, kind):
    client, seen = fake_server(ok(stop_reason=stop_reason))
    result = asyncio.run(client.call(REQUEST))
    assert result.error is kind and result.output is None
    assert len(seen) == 1  # the SDK does not retry these; the runner does


@pytest.mark.parametrize(
    "text, why",
    [("not json", "not JSON"), ('{"patterns": "a"}', "does not match the schema"), ('{"other": []}', "does not match the schema")],
)
def test_invalid_output(text, why):
    client, _ = fake_server(ok(text=text))
    result = asyncio.run(client.call(REQUEST))
    assert result.error is ErrorKind.INVALID_OUTPUT and result.output is None
    assert result.detail.startswith(why)
    assert result.text == text


def test_key_is_stable():
    settings = {"model": "m", "max_tokens": 10, "effort": "medium"}
    assert call_key(settings, REQUEST) == call_key(dict(reversed(settings.items())), REQUEST)


@pytest.mark.parametrize(
    "change",
    [
        {"settings": {"model": "other", "max_tokens": 10, "effort": "medium"}},
        {"settings": {"model": "m", "max_tokens": 10, "effort": "high"}},
        {"system": "different"},
        {"prompt": "different"},
        {"schema": {"type": "object"}},
        {"item_id": "batch-2"},
        {"replicate": 2},
        {"shared": "a codebook"},
    ],
)
def test_key_changes_with_every_part(change):
    settings = {"model": "m", "max_tokens": 10, "effort": "medium"}
    fields = {k: v for k, v in change.items() if k != "settings"}
    changed = Request(**{**REQUEST.__dict__, **fields})
    assert call_key(change.get("settings", settings), changed) != call_key(settings, REQUEST)


def test_fake_client_follows_its_script():
    client = FakeClient(
        script={"batch-1": [ErrorKind.RATE_LIMITED, "not json", {"patterns": ["x"]}]},
        default={"patterns": []},
    )
    results = [asyncio.run(client.call(REQUEST)) for _ in range(4)]
    assert [r.error for r in results] == [ErrorKind.RATE_LIMITED, ErrorKind.INVALID_OUTPUT, None, None]
    assert results[3].output == {"patterns": ["x"]}  # the last entry repeats
    other = asyncio.run(client.call(Request(item_id="batch-2", prompt="p", schema=SCHEMA)))
    assert other.output == {"patterns": []}
    assert len(client.calls) == 5


def test_fake_client_counts_replicates_separately():
    client = FakeClient(script={"batch-1": [ErrorKind.REFUSED, {"patterns": []}]})
    first = asyncio.run(client.call(REQUEST))
    replicate = asyncio.run(client.call(Request(**{**REQUEST.__dict__, "replicate": 2})))
    assert first.error is ErrorKind.REFUSED and replicate.error is ErrorKind.REFUSED


def test_key_without_shared_is_unchanged():
    # Requests without a shared prefix keep the keys they had before prompt caching, so old logs still match.
    settings = {"model": "m", "max_tokens": 10, "effort": "medium"}
    parts = {"settings": settings, "system": REQUEST.system, "prompt": REQUEST.prompt, "schema": SCHEMA,
             "item_id": "batch-1", "replicate": 1}
    assert call_key(settings, REQUEST) == hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def test_shared_prefix_is_sent_marked_for_caching():
    body = message()
    body["usage"] = {"input_tokens": 40, "output_tokens": 30, "cache_read_input_tokens": 900,
                     "cache_creation_input_tokens": 0}
    client, seen = fake_server(lambda request: httpx2.Response(200, json=body))
    shared = Request(item_id="t-1", prompt="<transcript>…</transcript>", schema=SCHEMA, system="s", shared="<codebook>…")
    result = asyncio.run(client.call(shared))
    assert json.loads(seen[0].content)["messages"] == [{"role": "user", "content": [
        {"type": "text", "text": "<codebook>…", "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "<transcript>…</transcript>"}]}]
    assert (result.input_tokens, result.cache_read_tokens, result.cache_write_tokens) == (40, 900, 0)
    # Sonnet 5.6: $2 input, $10 output, $0.10 cache read per million tokens
    assert cost(result, PRICES["claude-sonnet-5-6"]) == pytest.approx((40 * 2 + 30 * 10 + 900 * 0.10) / 1e6)


def test_cost_of_cache_writes_and_reads():
    r = Result("k", "i", 1, input_tokens=100, output_tokens=10, cache_read_tokens=1000, cache_write_tokens=2000)
    assert cost(r, (2.0, 10.0, 2.5, 0.1)) == pytest.approx((100 * 2 + 10 * 10 + 2000 * 2.5 + 1000 * 0.1) / 1e6)
    assert cost(r, (2.0, 10.0)) == pytest.approx((100 * 2 + 10 * 10 + 2000 * 2.5 + 1000 * 0.2) / 1e6)  # default 1.25x, 0.1x
