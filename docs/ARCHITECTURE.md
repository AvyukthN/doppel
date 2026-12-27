# How Doppel's code fits together

Updated with each step we build. Solid boxes are built; dashed grey boxes are designed (see `DECISIONS.md`) but not built yet. The pipeline picture is `pipeline.svg`, drawn by hand so the layout stays as is.

## The pipeline

![Doppel pipeline: Stage 1 (load, task_context) feeding Stage 2 (split, sample, batch, then planned discovery, codebook, annotation)](pipeline.svg)

Solid arrows carry data between built steps. Short dark dashed arrows lead to output printed for you to check. Grey dashed arrows are planned connections.

## The data passed between them

All in `src/doppel/types.py`.

```mermaid
classDiagram
    direction LR
    class Transcript {
        id: str
        epoch: int
        arm: str
        outcome: str
        steps: list~Step~
    }
    class Step {
        number: int
        message: int
        role: str
        type: str
        generated: bool
        text: str
    }
    class Context {
        text: str
        removed: list
        flags: list
    }
    class Batch {
        text: str
        transcripts: dict label → Transcript
        tokens: int
    }
    class Report {
        total: Counter
        kept: Counter
        issues: list~Issue~
    }
    class Issue {
        arm: str
        case: str
        sample: str
        dropped: bool
    }
    Transcript "1" *-- "many" Step
    Batch "1" o-- "many" Transcript
    Report "1" *-- "many" Issue
```

## Files

| File | Functions you call | What it does |
|---|---|---|
| `load.py` | `load(baseline, intervention, score)` | Reads both logs, applies the checks table in `DECISIONS.md`, turns each kept sample into a `Transcript` of `Step`s, and returns them with a `Report`. |
| `judge_input.py` | `task_context(transcripts, use)`, `preview(context)`, `judge_text(transcript, context)`, `run_text(transcript)` | Builds what a judge reads. `task_context` diffs the prompts (or uses the baseline prompt), `run_text` writes one run's steps in tags without the final answer text, and `judge_text` puts the two together for one transcript. |
| `split.py` | `split(transcripts, fitting, seed)` | Splits each arm × outcome group into fitting and measuring sets. Also holds `groups` and `print_groups`, shared with `batch.py`. |
| `batch.py` | `sample(fitting, n, seed)`, `batch(transcripts, context, budget=25000, seed)` | Picks up to n per group for discovery, then packs them into labelled batches under a token budget. |
| `types.py` | (none) | The data classes above. |

Every function that involves chance takes a `seed`, so the same logs and seeds always give the same result.
