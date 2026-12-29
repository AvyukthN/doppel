"""Build the results viewer for the LW-post annotation run (no API calls).

Run from the repo root:  uv run python examples/lw_post/view.py
Then open examples/lw_post/runs/annotation/viewer.html in a browser.
"""

import json
from pathlib import Path

from annotate import held_out

from doppel.viewer import build_viewer

RUNS = Path(__file__).parent / "runs"

groups, _ = held_out()
calls = [json.loads(line) for line in (RUNS / "annotation" / "calls.jsonl").read_text().splitlines() if line.strip()]
path = build_viewer(RUNS / "annotation", RUNS / "merge" / "codebook.yaml", [t for ts in groups.values() for t in ts],
                    RUNS / "annotation" / "viewer.html", title="Kimi K2.6 · senior-engineer review vs baseline",
                    model="claude-sonnet-5-6", cost=sum(c["cost"] for c in calls))
print(f"wrote {path}")
