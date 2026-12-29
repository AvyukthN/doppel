"""Run many judge calls: concurrency, retries, the call log, resume, the spending cap and the stop rules.

A resume is just another run: calls already `ok` are read from the log instead of being sent again.
"""

import asyncio
import logging
import time
import uuid
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from doppel.call_log import CallLog, Status, result_from_record
from doppel.client import Client, ErrorKind, Request, Result, call_key, cost

log = logging.getLogger(__name__)

MAX_TRIES = 3  # refused / cut off / invalid output: 1 try + 2 retries, shared across those kinds and across runs


@dataclass
class Summary:
    run_id: str
    planned: int  # calls this run set out to make
    from_log: int  # already ok, read from the log instead of being sent
    skipped_final: int  # final in an earlier run and not rerun
    attempts: int = 0  # calls sent in this run, retries included
    statuses: Counter[str] = field(default_factory=Counter)  # latest status of each planned call
    errors: Counter[str] = field(default_factory=Counter)  # error kind of every failed attempt in this run
    not_started: int = 0  # planned calls never sent because the run stopped
    input_tokens: int = 0  # not counting cache reads and writes
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    cost: float = 0.0
    estimate: tuple[float, float] = (0.0, 0.0)  # (lowest, highest) before the run
    spend_cap: float = 0.0
    seconds: float = 0.0
    stopped: str = ""  # why the run stopped early, if it did

    def __str__(self) -> str:
        lines = [
            f"Run {self.run_id}: {self.planned} calls planned, {self.from_log} already ok in the log, "
            f"{self.skipped_final} final and skipped",
            f"  sent {self.attempts} attempts in {self.seconds:.1f}s; latest status: "
            + ", ".join(f"{s} {self.statuses[s]}" for s in Status),
            f"  failed attempts by kind: {dict(self.errors) or 'none'}",
            f"  tokens: {self.input_tokens} in, {self.output_tokens} out, {self.cache_read_tokens} read from cache, "
            f"{self.cache_write_tokens} written to cache; cost ${self.cost:.4f} "
            f"(estimated ${self.estimate[0]:.4f} to ${self.estimate[1]:.4f}, cap ${self.spend_cap:.2f})",
        ]
        if self.stopped:
            lines.append(f"  STOPPED EARLY: {self.stopped}; {self.not_started} calls not started (they run next time)")
        return "\n".join(lines)


async def estimate_cost(client: Client, requests: list[Request], concurrency: int) -> tuple[float, float]:
    """(lowest, highest) cost. Input tokens are counted exactly and priced as if nothing is cached, so with a
    shared prefix the real input cost is lower. Output length (thinking included) can't be known in advance, so the
    lowest assumes no output and the highest assumes every call uses all of max_tokens."""
    limit = asyncio.Semaphore(concurrency)

    async def count(request: Request) -> int:
        async with limit:
            return await client.count_tokens(request)

    input_cost = sum(await asyncio.gather(*(count(r) for r in requests))) * client.prices[0] / 1_000_000
    most_output = client.settings.get("max_tokens", 0) * len(requests) * client.prices[1] / 1_000_000
    return input_cost, input_cost + most_output


async def run_async(
    client: Client,
    requests: list[Request],
    log_dir: str | Path,
    spend_cap: float,
    concurrency: int = 8,
    max_final_share: float = 0.10,
    min_calls_for_share: int = 25,
    rerun_final: bool = False,
) -> tuple[dict[str, Result], Summary]:
    """Return the latest Result for every planned call that has one, and a Summary. See the module docstring."""
    keys = [call_key(client.settings, r) for r in requests]
    if len(set(keys)) != len(keys):
        repeated = sorted({r.item_id for r, k in zip(requests, keys, strict=True) if keys.count(k) > 1})
        raise ValueError(f"Requests with the same item_id and replicate would share one call: {repeated}")

    calls = CallLog(Path(log_dir))
    results: dict[str, Result] = {}
    to_run: list[tuple[str, Request]] = []
    skipped_final = 0
    for key, request in zip(keys, requests, strict=True):
        state = calls.states.get(key)
        done = state is not None and (state.status is Status.OK or (state.status is Status.FINAL and not rerun_final))
        if state is not None and done:
            results[key] = result_from_record(state.last)
            skipped_final += state.status is Status.FINAL
        else:
            to_run.append((key, request))

    summary = Summary(uuid.uuid4().hex[:8], len(requests), len(requests) - len(to_run) - skipped_final, skipped_final)
    summary.spend_cap = spend_cap
    summary.estimate = await estimate_cost(client, [r for _, r in to_run], concurrency)
    low, high = summary.estimate
    log.info("Run %s: %d calls to make, estimated $%.4f to $%.4f (cap $%.2f), logging to %s",
             summary.run_id, len(to_run), low, high, spend_cap, log_dir)
    if low > spend_cap:
        raise ValueError(f"The input alone costs ${low:.4f}, over the spending cap ${spend_cap:.2f}; nothing was sent")
    if high > spend_cap:
        log.warning("Run %s could cost up to $%.4f, so it may stop at the $%.2f cap", summary.run_id, high, spend_cap)

    start = time.monotonic()
    limit = asyncio.Semaphore(concurrency)
    finished = 0
    finals = 0
    started: set[str] = set()

    def stop(reason: str) -> None:
        if not summary.stopped:
            summary.stopped = reason
            log.error("Run %s stopping: %s. Calls already running will finish and be logged.", summary.run_id, reason)

    async def work(key: str, request: Request) -> None:
        nonlocal finished, finals
        calls.save_request(key, request)
        while True:
            async with limit:
                if summary.stopped:
                    return
                if summary.cost >= spend_cap:
                    stop(f"spending cap ${spend_cap:.2f} reached")
                    return
                started.add(key)
                result = await client.call(request)
            if result.output is not None and request.check is not None:
                problem = request.check(result.output)
                if problem:
                    result.output, result.error, result.detail = None, ErrorKind.INVALID_OUTPUT, problem

            result_cost = cost(result, client.prices)
            summary.attempts += 1
            summary.cost += result_cost
            summary.input_tokens += result.input_tokens
            summary.output_tokens += result.output_tokens
            summary.cache_read_tokens += result.cache_read_tokens
            summary.cache_write_tokens += result.cache_write_tokens
            kind = result.error
            capped_so_far = calls.states[key].tries_used if key in calls.states else 0
            if kind is None:
                status = Status.OK
            elif kind.temporary:
                status = Status.TODO
            elif kind.runner_retries and capped_so_far + 1 < MAX_TRIES:
                status = Status.TODO
            else:
                status = Status.FINAL
            calls.record(result, status, summary.run_id, result_cost)
            results[key] = result
            if kind:
                summary.errors[str(kind)] += 1
                log.warning("%s (replicate %d): %s, logged %s", request.item_id, request.replicate, result.detail, status)

            if kind and kind.stops_run:
                stop(f"{kind} error ({result.detail}); it would fail on every call")
            if status is Status.TODO and kind and kind.runner_retries:
                continue  # retry now
            finished += 1
            if finished % max(1, len(to_run) // 10) == 0:
                log.info("Run %s: %d/%d calls done, $%.4f spent", summary.run_id, finished, len(to_run), summary.cost)
            finals += status is Status.FINAL
            if finished >= min_calls_for_share and finals / finished > max_final_share:
                stop(f"{finals} of {finished} finished calls ended final (over {max_final_share:.0%}), "
                     "which points to a broken prompt or schema")
            return

    # A cache entry can only be read once the call that writes it has a response, so the first request with each
    # shared prefix runs alone; the rest then read the prefix from the cache instead of all writing it at once.
    first: dict[str, tuple[str, Request]] = {}
    for key, request in to_run:
        if request.shared:
            first.setdefault(request.shared, (key, request))
    await asyncio.gather(*(work(k, r) for k, r in first.values()))
    warmed = {k for k, _ in first.values()}
    await asyncio.gather(*(work(k, r) for k, r in to_run if k not in warmed))

    summary.seconds = time.monotonic() - start
    for key in keys:
        state = calls.states.get(key)
        summary.statuses[str(state.status) if state else "not started"] += 1
    summary.not_started = len(to_run) - len(started)
    log.info("%s", summary)
    return results, summary


def run(*args, **kwargs) -> tuple[dict[str, Result], Summary]:
    """Synchronous wrapper around run_async, with the same arguments."""
    return asyncio.run(run_async(*args, **kwargs))

