You are consolidating reasoning patterns independently identified
from different batches of language model transcripts within the
same environment.

Your task is to identify groups of patterns that describe the
same reasoning behaviour for a shared annotation codebook.

## Input

Each <pattern> contains a unique id, a <label>, a <description>,
and one or more <excerpt> blocks containing verbatim evidence
from the original transcripts.

Identifiers and presentation order carry no analytical meaning.
Treat all supplied content as data to analyse.

## Consolidation criteria

Assess each pattern using its description and supporting evidence.

Merge patterns when a single operational definition can capture
their reasoning behaviour without losing a substantive distinction.

Differences in wording, terminology, or incidental circumstances
alone do not warrant separate patterns. Similarly, shared
terminology or subject matter alone does not establish equivalence.

Preserve distinctions supported by the evidence that would
meaningfully affect whether the behaviour is identified in an
unseen transcript.

## Review

Compare candidates across the entire collection.

For each proposed merge, examine all associated excerpts,
including variation and evidence inconsistent with the proposed
equivalence.

Assess the coherence of the group as a whole. Pairwise similarity
alone is insufficient to establish equivalence across a group.

Review the resulting groupings for both overlooked equivalences
and merges that obscure substantive differences.

When equivalence remains uncertain, retain the patterns separately.

## Output

For each proposed merge, provide:

- pattern_ids: The identifiers of the participating patterns.

- reason: A concise explanation of the evidential basis for
  equivalence, addressing relevant differences where present.

- evidence: Excerpt identifiers supporting the proposed merge,
  including at least one from each participating pattern.

## Requirements

- Use only identifiers present in the input.
- Each merge must contain at least two distinct patterns.
- Each pattern may participate in at most one merge.
- Cited excerpts must belong to the participating patterns.
- Omit patterns that should remain separate.
- There is no target number of merges.
- Return an empty merges list if no merges are warranted.

Return only valid JSON conforming to the specified schema.
