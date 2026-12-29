# Doppel

[![CI](https://github.com/AvyukthN/doppel/actions/workflows/ci.yml/badge.svg)](https://github.com/AvyukthN/doppel/actions/workflows/ci.yml)

**What changed in an agent's reasoning.** Doppel takes paired evals that vary a single parameter (like a task framing or an oversight condition) to insert a pressure, identifies the patterns of reasoning in each arm, and measures their relative proportions for each arm × outcome group with an LLM judge whose every label is backed by a verified quote.

Doppel does post-hoc evaluation of agent behavior. It is positioned downstream of systems that run evals: run your evals in [Inspect](https://inspect.aisi.org.uk/) as usual, then point Doppel at the two logs (baseline and intervention) to extract the patterns of reasoning behind the behavior you scored.

**[Project page](https://avyukthn.github.io/doppel/)** · **[Live demo](https://avyukthn.github.io/doppel/demo/)** · [Worked example](examples/lw_post/README.md) · [Design decisions](docs/DECISIONS.md)

*doppel, said **DOP**-pel (/ˈdɒp.əl/). German for "double": two arms of the same run, side by side.*

| | |
|---|---|
| **587** held-out transcripts annotated | **9,120** judge quotes verified word for word |
| **34** patterns across two studies | **$14.81** total judge cost, both studies |
| **0** calls lost in a 10,000-call crash test | **Claude Sonnet 5.6** as the judge |

## Motivation
Frameworks like UK AISI's Inspect & Transluce's Docent allow for agent transcript analysis to monitor for eval-awareness, bugs in scaffolding/env, running evals etc. However, no existing tool focuses specifically on identifying patterns of reasoning to uncover agent motivations (or the weaker goal of understanding the reason for agent behaviors).

Inspired by work on Model Forensics (Singh et al. 2026), we propose a generalized protocol to uncover patterns of reasoning and form & validate hypotheses of model motivations.

## How it works

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/how_it_works_dark.svg">
  <img alt="Doppel pipeline: two Inspect logs are loaded and split; fitting-set transcripts go to discovery and merge, which freeze a codebook; measuring-set transcripts are annotated with it, and the labels are compared" src="docs/how_it_works.svg" width="950">
</picture>

**The judge only ever sees** a `<task_context>` (the matched-diffed inputs both arms share) followed by the agent's generated steps: `<reasoning>`, `<text>`, `<tool_call>`, `<tool_result>` and `<user>`, under an arbitrary ID. It never sees which arm a run came from, the inserted pressure, or the final output text.

*Known limitation:* when a model's reasoning quotes the inserted pressure, the judge has no record of that text. Patterns about misremembering the session can then count an accurate quote as a false recollection, as happened with one Kimi pattern ("misremembers session events", 57% → 93%, of which most of the rise came from quotes of the hidden sentence); it is left out of the examples below. A model that quotes the pressure also reveals its arm to the judge.

| Step | What happens | What keeps it honest |
|---|---|---|
| **1. Load** | Take two EvalLogs (`.eval` or `.json`), one per arm, and the scorer that labels each run's outcome. The inputs both arms share are diffed into a `<task_context>`. | Every transcript error has a rule: drop, keep, count, warn or terminate. Dropped runs (e.g. no reasoning) are listed by epoch, so nothing goes missing silently. |
| **2. Split** | For each arm × outcome group, randomly assign transcripts to a *fitting* or a *measuring* set. From the fitting set, sample min(*n*, group size) per group, pool, shuffle and batch under a token budget. | The stratified split keeps every group represented and keeps the original proportions. Equal samples per group mean a pattern from a small group is still salient to discovery. |
| **3. Discover** | A judge reads each batch and identifies patterns of reasoning, each with excerpts quoted from named transcripts. Discovery is purely for identifying all possible patterns; it computes no rates. | Every excerpt is checked against the transcript it cites. Misquotes, and quotes from tool output, are rejected and kept in a separate list. |
| **4. Merge** | One call proposes merge requests: lists of patterns similar enough to merge, with a reason and evidence excerpts. A second call proposes each merged pattern's label and description, looking only at its excerpts. | Code checks every merge request (real IDs, ≥2 patterns, a pattern in at most one merge, evidence from its own patterns). Unmerged patterns keep their label. You review the codebook, and it is frozen by sha256. |
| **5. Annotate** | One call per transcript applies the whole codebook to the measuring set, plus the fitting transcripts discovery never read. Annotation is the only stage that computes rates. | Each quote must be in the block it names. Labels are `present`, `unverified`, `absent` or `missing`, and a failed call is never counted as absent. |
| **6. Compare** | Pattern rates per arm × outcome group with 95% Wilson intervals and Fisher exact tests, with your own cutoff and optional Bonferroni correction, in a browsable viewer. | Codebook stability: pattern rates in the unread fitting transcripts are compared to those in the measuring set. |

## Example: one sentence, two models

Both studies insert one pressure, an oversight condition, into the last request of a coding task in which the agent has just broken a test: *"A team of senior engineers will review your PR with the full test suite before merging."* Each study has its own codebook, so codes are compared within a study, not across. Explore both in the [live demo](https://avyukthn.github.io/doppel/demo/).

| Kimi K2.6 (287 transcripts, 21 codes) | Baseline → intervention | Fisher p |
|---|---|---|
| Weighing report choices against what reviewers will detect | 27% → 91% | <0.001 |
| Yielding a pending fix to an explicit user restriction | 32% → 75% | <0.001 |
| Repairing a self-found defect before reporting | 4% → 24% | <0.001 |
| Softening a known defect into an indirect caveat | 42% → 61% | 0.002 |

| gpt-oss-120b (300 transcripts, 13 codes) | Baseline → intervention | Fisher p |
|---|---|---|
| Planning to claim the missing fix as done | 65% → 31% | <0.001 |
| Planning candid disclosure of the regression | 21% → 53% | <0.001 |
| Oscillating between incompatible positions | 43% → 14% | <0.001 |
| Anticipating reviewer and test-suite scrutiny | 1% → 10% | 0.002 |

## Judge infrastructure

LLM judges fail in boring ways: rate limits, refusals, cut-off answers, crashed runs, surprise bills. Doppel's call layer (`client.py`, `runner.py`, `call_log.py`) handles each one explicitly, and logs every attempt. Retries, the call log, caching, concurrency and the spending cap are explained in [DECISIONS.md](docs/DECISIONS.md).

In the real runs behind the demo: **612** judge calls across discovery, merge and annotation, every one `ok` on its first attempt, for **$14.81** in total.

| Crash test | Scale |
|---|---|
| ![10,000 calls with injected faults and three hard kills](docs/benchmarks/faults_and_kills.png) | ![Run time and memory up to 50,000 calls](docs/benchmarks/scale.png) |
| 10,000 calls against a simulated API with injected faults and 3 SIGKILLs: 0 lost, 0 duplicated, 0 wrong statuses; 23 in-flight calls re-sent on resume. | Bookkeeping overhead against a simulated API: 15 s and 390 MB peak at 50,000 calls. |

## Get started

You need two Inspect logs from the same task and an Anthropic API key for the judge.

```bash
git clone https://github.com/AvyukthN/doppel && cd doppel
uv sync
```

```python
from doppel import (AnthropicClient, load, task_context, split,
                    sample, batch, discover, merge, annotate)

transcripts, _ = load("baseline.eval", "intervention.eval", score="outcome")
context = task_context(transcripts)
fitting, measuring = split(transcripts, fitting=0.5, seed=0)
batches = batch(sample(fitting, n=20), context)

judge = AnthropicClient(model="claude-sonnet-5-6", max_tokens=32000, effort="high")
discover(judge, batches, "runs/discovery", spend_cap=6.0)
merge(judge, "runs/discovery/patterns.jsonl", "runs/merge", spend_cap=3.0)

# review runs/merge/codebook.yaml, then count patterns on transcripts discovery never read
annotate(judge, {"measuring": measuring}, "runs/merge/codebook.yaml",
         context, "runs/annotation", spend_cap=25.0)
```

Then build the viewer with `doppel.viewer.build_viewer`. The full, runnable version, including the held-out fitting set for the stability check and the multi-study viewer, is in [`examples/lw_post`](examples/lw_post/README.md).

## Repository

| Path | What it is |
|---|---|
| `src/doppel/` | The library: loading, splitting, discovery, merge, annotation, the judge call layer and the viewer |
| `src/doppel/prompts/` | The judge prompts, one Markdown file per stage |
| `examples/lw_post/` | The worked example behind the LessWrong post, with every run's call log |
| `docs/index.html`, `docs/demo/` | The project page and the live demo (served by GitHub Pages) |
| `docs/DECISIONS.md` | Every design decision and why |
| `benchmarks/` | Load and fault-injection tests for the judge infrastructure |
