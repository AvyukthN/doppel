"""One judge call: a request goes in, a Result comes out.

A client never raises for a failed call. Every failure becomes a Result with an `error`,
so the runner can log it and decide what to do (see "Judge call errors" in docs/DECISIONS.md).
"""

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal, Protocol

import anthropic
import jsonschema
from anthropic.types import OutputConfigParam

MODEL = "claude-sonnet-5-6"
# Dollars per million tokens: (input, output). Thinking tokens are billed as output.
# Dollars per million tokens: (input, output, cache write with the 5-minute lifetime, cache read).
PRICES = {
    "claude-sonnet-5-6": (2.0, 10.0, 2.50, 0.10),
    "claude-opus-5-6": (4.0, 20.0, 5.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}


class ErrorKind(StrEnum):
    RATE_LIMITED = "rate_limited"  # 429
    SERVER = "server"  # 5xx, 529 overloaded, and 408/409, which the SDK also retries
    NETWORK = "network"  # no response: connection error or timeout
    ACCESS = "access"  # 401, 402, 403, 404: would fail on every call, so the run stops
    BAD_REQUEST = "bad_request"  # any other 4xx: something about this one request
    REFUSED = "refused"  # stop_reason "refusal"
    CUT_OFF = "cut_off"  # stop_reason "max_tokens"
    INVALID_OUTPUT = "invalid_output"  # not JSON, or JSON that fails the schema

    @property
    def temporary(self) -> bool:
        """Logged `todo` so the next run tries again. The SDK has already retried these."""
        return self in (ErrorKind.RATE_LIMITED, ErrorKind.SERVER, ErrorKind.NETWORK)

    @property
    def runner_retries(self) -> bool:
        """Retried by our runner (3 tries in total), then logged `final`."""
        return self in (ErrorKind.REFUSED, ErrorKind.CUT_OFF, ErrorKind.INVALID_OUTPUT)

    @property
    def stops_run(self) -> bool:
        return self is ErrorKind.ACCESS


@dataclass(frozen=True)
class Request:
    item_id: str  # the batch or transcript this call judges
    prompt: str  # the user message (after `shared`, if set)
    schema: dict[str, Any]  # JSON schema the answer must match
    system: str = ""
    replicate: int = 1  # judge the same item more than once by raising this
    # The start of the user message when it is the same across many requests (e.g. a codebook). It is sent first,
    # marked for prompt caching, so later requests read it from the cache at a fraction of the input price.
    shared: str = ""
    # Extra check on a schema-valid answer: returns why it is invalid, or "". A failure counts as invalid output.
    # Not part of the call key, so answers already ok in the log are not checked again.
    check: Callable[[dict[str, Any]], str] | None = field(default=None, compare=False, repr=False)


@dataclass
class Result:
    key: str
    item_id: str
    replicate: int
    output: dict[str, Any] | None = None  # the parsed answer; set only when error is None
    error: ErrorKind | None = None
    detail: str = ""  # what went wrong, in words
    text: str = ""  # the raw answer text
    raw: dict[str, Any] | None = None  # the full response JSON, or the error body
    input_tokens: int = 0  # not counting cache reads and writes
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: str | None = None
    model: str = ""
    request_id: str | None = None
    latency: float = 0.0  # seconds, including the SDK's retries

    @property
    def ok(self) -> bool:
        return self.error is None


def call_key(settings: dict[str, Any], request: Request) -> str:
    """Same model, settings, prompt, schema, item and replicate -> same key, so a rerun reuses the call."""
    parts = {
        "settings": settings,
        "system": request.system,
        "prompt": request.prompt,
        "schema": request.schema,
        "item_id": request.item_id,
        "replicate": request.replicate,
    }
    if request.shared:  # only when set, so keys of requests without it are unchanged
        parts["shared"] = request.shared
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


class Client(Protocol):
    settings: dict[str, Any]  # everything about the model call that can change the answer; part of the key
    prices: tuple[float, ...]  # dollars per million tokens: (input, output) or (input, output, cache write, cache read)

    async def call(self, request: Request) -> Result: ...

    async def count_tokens(self, request: Request) -> int: ...


def cost(result: Result, prices: tuple[float, ...]) -> float:
    """Dollars for one attempt. Without cache prices, writes are 1.25x and reads 0.1x the input price."""
    input_price, output_price = prices[0], prices[1]
    write, read = prices[2:4] if len(prices) >= 4 else (input_price * 1.25, input_price * 0.1)
    return (result.input_tokens * input_price + result.output_tokens * output_price
            + result.cache_write_tokens * write + result.cache_read_tokens * read) / 1_000_000


def user_content(request: Request) -> str | list[dict[str, Any]]:
    """The user message: plain text, or the shared part marked for caching followed by the rest."""
    if not request.shared:
        return request.prompt
    return [{"type": "text", "text": request.shared, "cache_control": {"type": "ephemeral"}},
            {"type": "text", "text": request.prompt}]


def parse_output(text: str, schema: dict[str, Any]) -> tuple[dict[str, Any] | None, str]:
    """Return (output, "") or (None, why it is invalid)."""
    try:
        output = json.loads(text)
    except json.JSONDecodeError as e:
        return None, f"not JSON: {e}"
    try:
        jsonschema.validate(output, schema)
    except jsonschema.ValidationError as e:
        return None, f"does not match the schema: {e.message}"
    return output, ""


def error_kind(status: int) -> ErrorKind:
    if status == 429:
        return ErrorKind.RATE_LIMITED
    if status >= 500 or status in (408, 409):
        return ErrorKind.SERVER
    if status in (401, 402, 403, 404):
        return ErrorKind.ACCESS
    return ErrorKind.BAD_REQUEST


STOP_REASON_ERRORS = {
    "refusal": ErrorKind.REFUSED,
    "max_tokens": ErrorKind.CUT_OFF,
    "schema_enforcement_failed": ErrorKind.INVALID_OUTPUT,
}


@dataclass
class AnthropicClient:
    model: str = MODEL
    max_tokens: int = 16000
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_retries: int = 4  # SDK retries for 408, 409, 429, 5xx and network errors, with backoff that honours Retry-After
    timeout: float = 300.0  # seconds per attempt
    sdk: anthropic.AsyncAnthropic | None = field(default=None, repr=False)  # tests pass one aimed at a fake server

    def __post_init__(self) -> None:
        if self.sdk is None:
            self.sdk = anthropic.AsyncAnthropic(max_retries=self.max_retries, timeout=self.timeout)
        if self.model not in PRICES:
            raise ValueError(f"No price for {self.model!r}; add it to PRICES so the spending cap works")
        self.prices = PRICES[self.model]
        self.settings = {"model": self.model, "max_tokens": self.max_tokens, "effort": self.effort}

    async def count_tokens(self, request: Request) -> int:
        """Input tokens for this request, from the free token-counting endpoint."""
        assert self.sdk is not None
        counted = await self.sdk.messages.count_tokens(
            model=self.model, system=request.system, messages=[{"role": "user", "content": user_content(request)}]  # type: ignore[list-item]
        )
        return counted.input_tokens

    async def call(self, request: Request) -> Result:
        assert self.sdk is not None
        result = Result(call_key(self.settings, request), request.item_id, request.replicate, model=self.model)
        start = time.monotonic()
        output_config: OutputConfigParam = {"effort": self.effort, "format": {"type": "json_schema", "schema": request.schema}}
        try:
            response = await self.sdk.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=request.system,
                messages=[{"role": "user", "content": user_content(request)}],  # type: ignore[list-item]
                output_config=output_config,
            )
        except anthropic.APIStatusError as e:
            result.error, result.detail = error_kind(e.status_code), f"HTTP {e.status_code}: {e.message}"
            result.raw = e.body if isinstance(e.body, dict) else None
            result.request_id = e.request_id
        except anthropic.APIConnectionError as e:  # includes APITimeoutError
            result.error, result.detail = ErrorKind.NETWORK, f"{type(e).__name__}: {e}"
        else:
            result.raw = response.to_dict()
            result.request_id = response._request_id
            result.model = response.model
            result.stop_reason = response.stop_reason
            result.input_tokens = response.usage.input_tokens
            result.output_tokens = response.usage.output_tokens
            result.cache_read_tokens = response.usage.cache_read_input_tokens or 0
            result.cache_write_tokens = response.usage.cache_creation_input_tokens or 0
            result.text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
            if response.stop_reason in STOP_REASON_ERRORS:
                result.error, result.detail = STOP_REASON_ERRORS[response.stop_reason], f"stop_reason {response.stop_reason}"
            else:
                result.output, result.detail = parse_output(result.text, request.schema)
                if result.output is None:
                    result.error = ErrorKind.INVALID_OUTPUT
        result.latency = time.monotonic() - start
        return result
