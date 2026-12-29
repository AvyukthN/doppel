"""A stand-in for AnthropicClient in tests: no network, no cost, and every failure on demand."""

import asyncio
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from doppel.client import ErrorKind, Request, Result, call_key, parse_output


@dataclass
class FakeClient:
    """`script` maps an item_id to what its calls return, in order: an answer (a dict, or a string
    to test invalid output) or an ErrorKind. The last entry repeats once the list runs out.
    Items not in the script return `default`."""

    script: Mapping[str, Sequence[dict[str, Any] | str | ErrorKind]] = field(default_factory=dict)
    default: dict[str, Any] = field(default_factory=dict)
    delay: float = 0.0  # seconds each call takes
    settings: dict[str, Any] = field(default_factory=lambda: {"model": "fake"})
    prices: tuple[float, float] = (2.0, 10.0)
    output_tokens: int = 0  # tokens each answer is billed for; 0 means len(answer) // 4
    calls: list[Request] = field(default_factory=list)  # every request, in the order made
    in_flight: int = 0
    max_in_flight: int = 0  # the most calls that were running at the same moment
    cached: set[str] = field(default_factory=set)  # shared prefixes already written to the fake cache

    async def count_tokens(self, request: Request) -> int:
        return (len(request.system) + len(request.shared) + len(request.prompt)) // 4

    async def call(self, request: Request) -> Result:
        tries = sum(r.item_id == request.item_id and r.replicate == request.replicate for r in self.calls)
        self.calls.append(request)
        # Like the API: a cached prefix is readable only once the call that wrote it has a response, so calls that
        # start before then write it too.
        readable = request.shared in self.cached
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
        finally:
            self.in_flight -= 1
        steps = self.script.get(request.item_id, [self.default])
        step = steps[min(tries, len(steps) - 1)]

        result = Result(call_key(self.settings, request), request.item_id, request.replicate, model="fake")
        result.input_tokens = await self.count_tokens(request)
        if request.shared:
            cached = len(request.shared) // 4
            result.input_tokens -= cached
            if readable:
                result.cache_read_tokens = cached
            else:
                result.cache_write_tokens = cached
                self.cached.add(request.shared)
        if isinstance(step, ErrorKind):
            result.error, result.detail = step, f"fake {step}"
            return result
        result.text = step if isinstance(step, str) else json.dumps(step)
        result.output_tokens = self.output_tokens or len(result.text) // 4
        result.output, result.detail = parse_output(result.text, request.schema)
        if result.output is None:
            result.error = ErrorKind.INVALID_OUTPUT
        return result
