# brizolite Ray Nova-14.1 · Criterion and candidate interaction

## Before training

Primary endpoint is macro top-one accuracy over 320 new public test
decisions, 80 each. Compare combined against Nova-14 relative and live
Jev 1.16 Choice. Report 5,000 paired within-task bootstrap draws, 95%
intervals, multiclass Brier, coverage and confidence. Separate two frozen
binary retention panels, including paired and exact group accuracy.
One seed 17, one ihky1 H100 job, 325 seconds, no retries. Reserve $0.52
against a conservative $0.60 free floor with confirmed zero spend cap.
This corrects the previous floor by including the Nova-12.7 expense.
The separate TypeSafe API ceiling is $1 across studies. Only public text
and options go to Jev. No test answers, task identifiers or Jev outputs
enter Modal. Qwen3-0.6B and Nova-14 relative remain immutable.

[Data](../checkpoints/ray-v14.1/data.json) records revisions, file hashes
and declared licenses. Use Hugging Face test parquet files for fancyzhx/ag_news
(news section), fancyzhx/dbpedia_14 (entity classification among gold and
three randomly sampled alternatives), CogComp/trec (converted default
test parquet, coarse answer type) and microsoft/wiki_qa (random positive
versus random negative from the same question). Select the first 80 unique
shuffled contexts per task fitting both formats below 192 tokens. TREC has
six options, news and entities four, retrieval two. Randomize all positions.
These are sampled public tasks, not full leaderboard metrics or live usage.
Qwen or Jev pretraining overlap is unknown. Raw data stays out of Git.

All updates start from the same adapter. One epoch, 176 updates each,
256 generated groups of four responsibility assignments, 128 ARC
Challenge training decisions and 1,024 binary replays from Nova-14.
Single keeps the old serialization. List adds all alternatives before
each candidate. Combined also rewards ranking changes for changed facts
and criteria and stable probabilities for irrelevant changes. Visible
tests list presentation with unchanged parent weights. Same order,
examples and optimizer for all three trained arms. The intervention
conditions are jointly ablated. No special routes or inference pairs.

## Results

[Scores](../checkpoints/ray-v14.1/summary.json) · [Jev responses](../checkpoints/ray-v14.1/jev.json) · [Runtime](../checkpoints/ray-v14.1/training.json) · [Adapters](../checkpoints/ray-v14.1/)

Each task has 80 decisions. Accuracy equally weights tasks. Lower Brier is better.

| System | News | DBpedia | TREC | WikiQA | Accuracy | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Nova-14 relative | 47 | 73 | 45 | 66 | 72.19% | .380 |
| Same weights, list visible | 51 | 69 | 44 | 59 | 69.69% | .483 |
| Single | 55 | 72 | 40 | 65 | 72.50% | .370 |
| List | 48 | 71 | 44 | 57 | 68.75% | .429 |
| Nova-14.1 combined | 50 | 72 | 45 | 58 | 70.31% | .429 |
| Jev 1.16 Choice | 71 | 80 | 77 | 74 | 94.38% | .094 |

All systems returned 320 answers. Uniform chance is 29.17%. Combined
won 30 and lost 36 against Nova-14, a −1.88 pp change (95% interval
−6.56 to +3.13). Against Jev it won 9 and lost 86, −24.06 pp
(−29.06 to −18.75). Intervals condition on these four tasks and one
training seed. They do not measure across-domain or across-seed variation.

Adding the list to a trained single-candidate format at inference cost
2.50 pp. Training with it cost 3.75 pp compared to single. The grouped
objective recovered 1.56 pp versus list (−0.31 to +3.44). These intervals
include zero. No evidence of an overall gain. On WikiQA, showing the list
repeats both passages in each comparison. This changes sequence length
and wording alongside candidate visibility. An interaction layer on
candidate vectors could test whether repetition causes the drop.

On TREC, 27 of 35 combined errors selected Description, versus 12 of
35 parent errors. On news the parent incorrectly chose Business 28 times,
versus 11 for combined, which instead incorrectly chose World news
17 times. This motivates testing label descriptions with unfamiliar
category sets. These four datasets are now development evidence.

| Binary retention | Original /640 | Nova-13 /640 | All four /160 |
|---|---:|---:|---:|
| Nova-14 rerun | 523 | 372 | 27 |
| Single | 506 | 380 | 28 |
| List | 513 | 385 | 37 |
| Combined | 514 | 383 | 36 |

The historical Nova-14 scores were 522 and 373. The rerun changes
batch composition and differs by one answer on each panel. Use the
matched rerun here. Standalone prompts do not include a candidate list.

## Runtime and reproduction

Qwen3-0.6B, 596,049,920 base and 1,278,209 trainable parameters per
adapter. NVIDIA H100 80 GB, peak allocated 12.37 GB. Training seconds
15.27 single, 15.12 list, 14.92 combined. Five warmups, 20 measured
batches per configuration. Combined GPU p50/p95 23.11/23.28 ms per
candidate, 23.13/25.36 ms per batch of eight, excluding tokenization.
These are not end-to-end choice timings. Jev network p50/p95 205.53/302.21 ms
per whole request. No direct speed comparison. [TypeSafe rates](https://docs.typesafe.ai/models.md)
imply about $0.0026 for the 124,294 recorded input tokens. After a DNS
failure only uncached requests were resumed. Modal app
ap-HtNXtUSjOpXdmoL9KObBO5 used $0.19203804 in credits, billed $0.
The client reported a heartbeat interruption. All output hashes verified.

Use [ray141_data](../experiments/ray141_data.py) with local test parquet
files named news, entity, trec and wiki under runs/ray141, the archived
Nova-14 caches and the pinned ARC source in RAY_TRAIN.json. Test paths
are data/test-00000-of-00001.parquet for news and wiki, dbpedia_14/test-00000-of-00001.parquet
for entities and default/test/0000.parquet on refs/convert/parquet for TREC.
Check the recorded file hashes. The local scorer experiments.ray141_eval
uses cached Jev probabilities. No API call is needed for rescoring.
The research class experiments.ray141_predict.Decision defaults to
combined. It was smoke-tested locally on one input per task. The CLI
default is unchanged.
