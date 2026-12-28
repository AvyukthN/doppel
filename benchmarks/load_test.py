"""Load test for the judge runner, using a fake client (no API calls, no cost).

    uv run python benchmarks/load_test.py           # all three experiments, results to docs/benchmarks/results.json
    uv run python benchmarks/plots.py               # draw the plots from those results

Experiments:
- faults: 10,000 calls with injected failures, killed (SIGKILL) at about 30%, 60% and 90%, resumed until done.
- scale: run time and peak memory for 1k to 50k calls.
- concurrency: calls per second against the concurrency limit, next to the best possible (concurrency / latency).

Each run happens in a child process so a kill is a real crash and peak memory is that run's own.
"""

import argparse
import json
import logging
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from faults import RATES, RecordingClient, check, make_requests, make_script

from doppel.runner import run

HERE = Path(__file__).parent
RESULTS = HERE.parent / "docs" / "benchmarks" / "results.json"


def worker(args: argparse.Namespace) -> None:
    """One run in this process; prints a JSON line with its own timing and peak memory."""
    logging.basicConfig(level=logging.ERROR)
    log_dir = Path(args.dir)
    script = make_script(args.n, args.seed, {k: v * args.fault_scale for k, v in RATES.items()})
    client = RecordingClient(script=script, delay=args.delay, record_path=log_dir / "sent.jsonl")
    start = time.monotonic()
    _, summary = run(client, make_requests(args.n), log_dir / "calls", spend_cap=1e9, concurrency=args.concurrency)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / 2**20 if sys.platform == "darwin" else peak / 2**10  # bytes on macOS, KiB on Linux
    print(json.dumps({"seconds": time.monotonic() - start, "peak_mb": peak_mb, "attempts": summary.attempts,
                      "todo": summary.statuses["todo"], "stopped": summary.stopped}))


def start_worker(log_dir: Path, n: int, seed: int, delay: float, concurrency: int, fault_scale: float) -> subprocess.Popen:
    """fault_scale multiplies every rate in RATES; 0 means no faults."""
    command = [sys.executable, str(Path(__file__)), "worker", "--dir", str(log_dir), "--n", str(n), "--seed", str(seed),
               "--delay", str(delay), "--concurrency", str(concurrency), "--fault-scale", str(fault_scale)]
    return subprocess.Popen(command, stdout=subprocess.PIPE, text=True)


def logged_lines(log_dir: Path) -> int:
    path = log_dir / "calls" / "calls.jsonl"
    return sum(1 for _ in path.open()) if path.exists() else 0


def faults_and_kills(n: int, seed: int = 0, kills: tuple[float, ...] = (0.3, 0.6, 0.9), delay: float = 0.005,
                     concurrency: int = 8, log_dir: Path | None = None, fault_scale: float = 1.0) -> dict:
    """Run to completion through injected failures and hard kills. Returns the timeline and the correctness counts."""
    log_dir = log_dir or Path(tempfile.mkdtemp(prefix="doppel-faults-"))
    timeline: list[tuple[float, int]] = []  # (seconds since start, calls logged)
    events: list[dict] = []
    start = time.monotonic()
    runs = 0
    pending_kills = list(kills)
    while True:
        runs += 1
        process = start_worker(log_dir, n, seed, delay, concurrency, fault_scale)
        events.append({"t": time.monotonic() - start, "event": "start"})
        while process.poll() is None:
            done = logged_lines(log_dir)
            timeline.append((time.monotonic() - start, done))
            if pending_kills and done >= pending_kills[0] * n:
                process.kill()  # SIGKILL: no cleanup, like a crash or a lost machine
                process.wait()
                events.append({"t": time.monotonic() - start, "event": "kill", "logged": done})
                pending_kills.pop(0)
                break
            time.sleep(0.05)
        else:
            output = json.loads(process.stdout.read().strip().splitlines()[-1]) if process.stdout else {}
            if output.get("todo", 0) == 0:
                break  # nothing left to retry
    timeline.append((time.monotonic() - start, logged_lines(log_dir)))
    counts = check(log_dir / "calls", log_dir / "sent.jsonl", n)
    return {"n": n, "runs": runs, "kills": len(kills), "timeline": timeline, "events": events, "counts": counts}


def scale(sizes: list[int], delay: float = 0.002, concurrency: int = 64) -> list[dict]:
    rows = []
    for n in sizes:
        with tempfile.TemporaryDirectory() as d:
            process = start_worker(Path(d), n, 0, delay, concurrency, fault_scale=0)
            out, _ = process.communicate()
            row = json.loads(out.strip().splitlines()[-1])
            rows.append({"n": n, "seconds": row["seconds"], "peak_mb": row["peak_mb"]})
            print(f"scale: {n} calls in {row['seconds']:.1f}s, peak {row['peak_mb']:.0f} MB", flush=True)
    return rows


def concurrency_sweep(limits: list[int], delay: float = 0.02, calls_per_slot: int = 40) -> list[dict]:
    rows = []
    for c in limits:
        n = max(200, calls_per_slot * c)
        with tempfile.TemporaryDirectory() as d:
            process = start_worker(Path(d), n, 0, delay, c, fault_scale=0)
            out, _ = process.communicate()
            row = json.loads(out.strip().splitlines()[-1])
            rows.append({"concurrency": c, "calls": n, "per_second": n / row["seconds"], "best": c / delay})
            print(f"concurrency {c}: {n / row['seconds']:.0f} calls/s (best {c / delay:.0f})", flush=True)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command")
    w = sub.add_parser("worker")
    w.add_argument("--dir", required=True)
    w.add_argument("--n", type=int, required=True)
    w.add_argument("--seed", type=int, default=0)
    w.add_argument("--delay", type=float, default=0.005)
    w.add_argument("--concurrency", type=int, default=8)
    w.add_argument("--fault-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.command == "worker":
        worker(args)
        return

    results: dict[str, Any] = {"faults": faults_and_kills(10_000)}
    print("faults:", json.dumps(results["faults"]["counts"]), flush=True)
    results["scale"] = scale([1_000, 5_000, 10_000, 20_000, 50_000])
    results["concurrency"] = concurrency_sweep([1, 2, 4, 8, 16, 32, 64, 128])
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=1))
    print(f"wrote {RESULTS}")


if __name__ == "__main__":
    main()
