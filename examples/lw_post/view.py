"""Build the results viewer for every study that has been annotated (no API calls).

Run from the repo root:  uv run python examples/lw_post/view.py
Then open docs/demo/index.html in a browser (docs/index.html links to it).
"""

import json
from collections import defaultdict
from math import comb
from pathlib import Path

import pyarrow.parquet as pq
from studies import STUDIES, held_out, runs

from doppel.viewer import build_index, build_viewer

SITE = Path(__file__).parents[2] / "docs" / "demo"  # served by GitHub Pages next to docs/index.html
MODEL = "claude-sonnet-5-6"


def fisher(a: int, b: int, c: int, d: int) -> float:
    """Two-sided Fisher exact test for [[a, b], [c, d]] (the same test the viewer uses)."""
    r1, r2, c1 = a + b, c + d, a + c
    p = [comb(r1, x) * comb(r2, c1 - x) / comb(r1 + r2, c1) for x in range(max(0, c1 - r2), min(r1, c1) + 1)]
    observed = comb(r1, a) * comb(r2, c1 - a) / comb(r1 + r2, c1)
    return min(1.0, sum(q for q in p if q <= observed * (1 + 1e-7)))


def spent(folder: Path) -> float:
    """Dollars spent by every call logged in a stage folder."""
    lines = (folder / "calls.jsonl").read_text().splitlines()
    return sum(json.loads(line)["cost"] for line in lines if line.strip())


def passing(labels: list[dict], codes: int) -> str:
    """How many codes differ between arms at p < 0.05, and at the Bonferroni cutoff."""
    counts: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    for row in labels:
        if row["label"] != "missing":
            k = counts[(row["code_id"], row["arm"])]
            k[0] += row["label"] == "present"
            k[1] += 1
    ps = []
    for code in {c for c, _ in counts}:
        (bk, bn), (ik, i_n) = counts[(code, "baseline")], counts[(code, "intervention")]
        ps.append(fisher(ik, i_n - ik, bk, bn - bk))
    return f"{sum(p < 0.05 for p in ps)} / {sum(p < 0.05 / codes for p in ps)}"


# Grouped by model, interventions in the order the post covers them.
MODELS = {"gpt-oss-120b": "GPT-OSS-120B", "kimi-k2.6": "Kimi-K2.6"}
ORDER = [f"{m}{a}" for m in MODELS for a in ("-faithful", "-description-read", "", "-reward")]
done = [s for s in ORDER if s in STUDIES and (runs(s) / "annotation" / "labels.parquet").exists()]
pages = [{"title": STUDIES[s]["title"], "href": f"{s}.html",
          "group": next(v for k, v in MODELS.items() if s.startswith(k))} for s in done]
SITE.mkdir(parents=True, exist_ok=True)
rows = []
for study, page in zip(done, pages, strict=True):
    folder = runs(study) / "annotation"
    groups, _ = held_out(study)
    cost = spent(folder)
    total = sum(spent(runs(study) / stage) for stage in ("discovery", "merge", "annotation"))
    build_viewer(folder, runs(study) / "merge" / "codebook.yaml", [t for ts in groups.values() for t in ts],
                 SITE / page["href"], title=page["title"], model=MODEL, cost=cost, studies=pages)
    labels = pq.read_table(folder / "labels.parquet").to_pylist()
    codes = len({r["code_id"] for r in labels})
    rows.append({**page, "model": MODEL, "transcripts": len({r["item_id"] for r in labels}), "patterns": codes,
                 "passing": passing(labels, codes), "cost": total})
    print(f"wrote {SITE / page['href']}")
print(f"wrote {build_index(rows, SITE / 'index.html', title='Why Do Models Misrepresent Their Work? · interventions vs baseline')}")
