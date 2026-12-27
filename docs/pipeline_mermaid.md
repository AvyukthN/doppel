# Doppel pipeline (Mermaid version)

The same pipeline as `pipeline.svg`, for viewers that draw Mermaid but can't load image files. Mermaid keeps each stage as a horizontal row only if no wire crosses a stage's edge, so the Stage 1 to Stage 2 connection is one labelled arrow between the rectangles.

```mermaid
flowchart TB
    subgraph S1 ["Stage 1: data ingestion"]
        direction LR
        logs[("Two Inspect logs<br/>.eval / .json")]
        load["<b>load()</b><br/>load.py<br/>checks samples, makes steps"]
        report[/"Report (printed)<br/>counts, drops, warnings"/]
        context["<b>task_context()</b><br/>judge_input.py<br/>prompt both arms share"]
        preview[/"<b>preview()</b> (printed)<br/>context, removed, flags"/]
        logs --> load
        load -.-> report
        load -- Transcripts --> context
        context -.-> preview
    end

    subgraph S2 ["Stage 2: pattern discovery and analysis"]
        direction LR
        split["<b>split()</b><br/>split.py<br/>fitting / measuring"]
        sample["<b>sample()</b><br/>batch.py<br/>up to n per group"]
        batch["<b>batch()</b><br/>batch.py<br/>labelled, under budget"]
        discovery["discovery<br/>patterns per batch"]
        codebook["codebook<br/>merge, review, lock"]
        annotate["annotation<br/>marks per transcript"]
        stability["stability check"]
        results["rates, comparison"]
        split -- fitting --> sample
        sample --> batch
        batch -- Batches --> discovery
        discovery --> codebook
        codebook --> annotate
        split -- measuring --> annotate
        annotate --> stability
        annotate --> results
    end

    S1 -- "Transcripts → split()<br/>Context → batch() and annotation" --> S2

    classDef planned stroke-dasharray: 5 5,color:#888
    class discovery,codebook,annotate,stability,results planned
```
