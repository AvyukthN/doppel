"""Draw the README figures from docs/benchmarks/results.json (made by load_test.py)."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

OUT = Path(__file__).parent.parent / "docs" / "benchmarks"
BLUE, ORANGE = "#257de0", "#f47230"  # categorical slots 1 and 2
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "figure.dpi": 150,
})


def faults_plot(r: dict) -> None:
    t, done = zip(*r["timeline"], strict=True)
    c = r["counts"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(t, done, color=BLUE, linewidth=2)
    for e in r["events"]:
        if e["event"] == "kill":
            ax.axvline(e["t"], color=ORANGE, linewidth=1.5, linestyle="--")
            ax.annotate("killed (SIGKILL)", (e["t"], e["logged"]), xytext=(4, -14), textcoords="offset points",
                        color=TEXT, fontsize=8)
    ax.set_title(f"{r['n']:,} judge calls through injected failures and {r['kills']} hard kills")
    ax.set_xlabel("seconds since start")
    ax.set_ylabel("attempts logged")
    ax.text(0.99, 0.04,
            f"{c['ok']:,} ok, {c['final']:,} final, {c['lost']} lost\n"
            f"{c['duplicate_ok']} calls paid twice after succeeding\n"
            f"{c['wrong_status']} statuses differing from the rules\n"
            f"{c['resent_in_flight']} in-flight calls re-sent after kills",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT,
            bbox={"boxstyle": "round,pad=0.4", "facecolor": "white", "edgecolor": GRID})
    fig.tight_layout()
    fig.savefig(OUT / "faults_and_kills.png")


def scale_plot(rows: list[dict]) -> None:
    n = [r["n"] for r in rows]
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.5, 3.4))
    left.plot(n, [r["seconds"] for r in rows], color=BLUE, linewidth=2, marker="o", markersize=5)
    left.set_title("Run time grows linearly")
    left.set_xlabel("judge calls")
    left.set_ylabel("seconds")
    right.plot(n, [r["peak_mb"] for r in rows], color=BLUE, linewidth=2, marker="o", markersize=5)
    right.set_title("Peak memory")
    right.set_xlabel("judge calls")
    right.set_ylabel("MB (whole process)")
    right.set_ylim(bottom=0)
    for ax in (left, right):
        ax.ticklabel_format(axis="x", style="plain")
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    fig.tight_layout()
    fig.savefig(OUT / "scale.png")


def concurrency_plot(rows: list[dict]) -> None:
    c = [r["concurrency"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(c, [r["best"] for r in rows], color=MUTED, linewidth=1.5, linestyle="--")
    ax.plot(c, [r["per_second"] for r in rows], color=BLUE, linewidth=2, marker="o", markersize=5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(c, [str(x) for x in c])
    ax.annotate("best possible (concurrency / latency)", (c[-2], rows[-2]["best"]), xytext=(-10, 10),
                textcoords="offset points", ha="right", color=MUTED, fontsize=8)
    ax.annotate("measured", (c[-2], rows[-2]["per_second"]), xytext=(8, -12), textcoords="offset points",
                color=TEXT, fontsize=8)
    ax.set_title("Throughput vs concurrency (20 ms fake latency)")
    ax.set_xlabel("calls allowed at once")
    ax.set_ylabel("calls per second")
    fig.tight_layout()
    fig.savefig(OUT / "concurrency.png")


if __name__ == "__main__":
    results = json.loads((OUT / "results.json").read_text())
    faults_plot(results["faults"])
    scale_plot(results["scale"])
    concurrency_plot(results["concurrency"])
    print(f"wrote 3 plots to {OUT}")
