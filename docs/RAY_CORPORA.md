# Candidate data for universal decisions

The [catalog](RAY_DATA.json) contains 86 public Hub metadata entries in
eight categories. 53 returned train previews (2,586 rows including
overlap with complete downloads). Others include gated, unsupported,
test-only or unavailable train configurations. Metadata revisions and the
dataset viewer's converted parquet revision can differ. The SHA-256 of
each downloaded file identifies the actual bytes.

| Inventory | Configurations | Rows |
|---|---:|---:|
| [Main train files](RAY_TRAIN.json) | 16 | 896,958 |
| [Additional BIG-bench train tasks](RAY_TASKS.json) | 46 | 55,856 |
| Total on disk | 62 | 952,814 |

These are 16 repositories, including 47 configurations of BIG-bench.
[Adapter audit](RAY_STREAM.json) found 811,701 rows in 46 configurations
that passed basic checks and had more than one correct-option index
across the configuration. This is a structural count before deduplication
or rights review. Another 1,005 rows passed the row-level check but their
configurations had one answer position. Keep those out until options are
properly reshuffled. Non-choice tasks need separate adapters.

- Negation, inference and paraphrase: Jina negation, SNLI, analytic
  entailment, disambiguation and contextual knowledge conflicts.
- Grounded yes/no: BoolQ and answerability derived from SQuAD v2.
- Selection: ARC Challenge, QASC, Quartz and CommonsenseQA.
- Intent and language: Banking77 and single-label GoEmotions.
- Candidate held-out families: logical deduction, temporal sequences,
  causal judgment and tracking shuffled objects. Reserve these before
  training. Some BIG-bench tasks have task-specific terms or benchmark
  exposure. They are quarantined for review.
- Retrieval and action datasets in the catalog need separate relevance
  and state-transition adapters. Do not mix their scores with classification.

The [reader](../experiments/ray96_stream.py) streams verified files into
context, question, options, index, source and config. No current v9.x model
can train on this unified format directly. An encoder for variable answer
sets and a matched scorer are required. No rows from this inventory went
into Ray v9.6. Downloaded data remains in ignored runs/ray96/ directories.
No MS MARCO repository was fetched. Source lineage, possible duplicates
with prior experiments, personal data and commercial redistribution rights
must be checked per source. Hub license tags are hints only. For the next
pilot, split by source and task, deduplicate before teacher labeling and
balance families to avoid SNLI dominating the mixture.

## Local reproduction

Use a fresh working directory with requests and pyarrow. Review the
manifest before replacing it as upstream revisions can change.

```sh
python -m experiments.ray96_catalog
python -m experiments.ray96_sources
python -m experiments.ray96_stream
```
