# Ray v9.3 · Rule paraphrases

## Locked design

Primary endpoint: macro fraction of pairs with **both** masks exactly right on
wording (24 pairs), atomic (12) and phones (12). Secondary: macro exact mask,
flip rate, seed agreement and legacy retention. Conditional 95% paired bootstrap
over unordered ranks within each family, averaging seeds first, 5000 draws.
Synthetic English, four places, high to low. New prompts and contexts, familiar
operations. Not a held-out operation test. Compare v9.2 with v9.3 on identical
inputs. Also run v9.1 as an older 17M reference. No Playground aliases.
Use all seeds 17, 29, 43. No checkpoint selection.

Parent v9 Executor for both arms. Same Ettin 17M, v9.2 parser, constrained
decoder, paired loss, 5 epochs × 500 batches of 128. Only the mixture changes.
40% replay, 20% atomic commands, 40% paired contextual rewrites.
Own synthetic generator experiments/ray93_data.py, seed 93, 64,000 rows,
40,161 distinct strings, rows.json SHA256
`4cefbf5b7c24e44b283cedcc1283378a5225a8ed4b055c94c9f392f21c9665c6`.
One Modal H100 job, 600 s timeout, retries disabled, free credits and zero
spend cap confirmed. No local optimization.

## Results

[Prompts](../checkpoints/ray-v9.3/prompts.json) · [Per-seed predictions](../checkpoints/ray-v9.3/predictions.json) · [Summary](../checkpoints/ray-v9.3/summary.json) · [Training](../checkpoints/ray-v9.3/training.json)

96 synthetic prompts in 48 pairs. Each prompt must select exactly the right
subset of four ranks. Each family carries one third of the macro average.
The pair score requires both paraphrases to pass. Prompt overlap after
lowercasing and stripping final periods, spaces and exclamation marks was zero
against the v9.1–9.3 parser corpora. This check does not cover pretraining.
Ranks, masks and much of the vocabulary repeat. The six target masks per
fresh family are balanced. A fixed guess gets 16.67% per family at best.
A uniform guess over 16 masks gets 6.25% exact, 0.39% paired if independent.

| Panel | Phrases | v9.2 exact | v9.3 exact | v9.2 paired | v9.3 paired |
|---|---:|---:|---:|---:|---:|
| Unseen wording of two-place rules | 48 | 7.64 | 15.28 | 0 | 0 |
| Atomic instructions in new frames | 24 | 44.44 | 100 | 30.56 | 100 |
| Phones by battery life | 24 | 50.00 | 59.72 | 33.33 | 47.22 |
| **Transfer macro** | 96 | **34.03** | **58.33** | **21.30** | **49.07** |
| Legacy nested | 24 | 100 | 100 | 100 | 100 |
| Legacy OR | 8 | 75 | 75 | 50 | 50 |
| Depth 3 / depth 4 | 48 each | 100 | 100 | 100 | 100 |
| Products | 32 | 7.29 | 87.50 | 4.17 | 83.33 |
| Documents | 32 | 11.46 | 88.54 | 4.17 | 81.25 |
| Game units | 32 | 22.92 | 91.67 | 16.67 | 83.33 |

Primary gain +27.78 pp [21.30, 34.26]. Six clusters per family, conditional
on the selected templates and seeds. The interval excludes template and
training uncertainty. Phone paired scores for seeds 17/29/43 were 100/0/0
and 100/41.67/0. Three-seed agreement on individual masks improved from
18.06% to 40.28%. Paraphrase disagreement fell from 50.93% to 28.24%.
Both agreeing on the wrong answer counts as agreement. Legacy macro exact
rose from 59.52% to 91.82%. Document relevance and game attributes are
supplied as ranks. These scores say nothing about retrieval or gameplay
from raw observations. Calibration, multi-step planning and Prism transfer
were not measured. The decoder emits sets without calibrated probabilities.

## What breaks

[Diagnostic](../checkpoints/ray-v9.3/diagnosis.json) on the same 48 phrases ×
3 seeds, exploratory. Of 122 errors, 66 preserved both ordinal leaves but
combined them incorrectly. In 56 errors the predicted leaf multiset also
differed. All 36 trials per construction failed on “Only X and Y place
qualify”, “Rule out both X and Y place” and “Finish neither X nor Y”.
For seed 17, “Only first and third place qualify” decodes as first third AND.
A single rank cannot satisfy both. The interpreter correctly executes the
wrong expression. Each pair of the wording test contains at least one of
these constructions. The current generator tends to map “and” to AND.
This is evidence for a shortcut, not a causal isolation of its source.
The two Playground strings rank first / finish first occur 289 / 267 times
in the training generator. Their recovery is a regression check only.

## Models of similar size

[Neighbor results](../checkpoints/ray-v9.3/neighbors.json) use mean pooling
over nonpadding tokens, L2 normalization and cosine top-1 over a fixed sample
of 4,096 unique v9.3 training strings with their masks (seed 93). No updates.
The same scorer and prompts apply. One deterministic run per frozen model.
Revisions are pinned in [the runner](../experiments/ray93_neighbors.py).
External weights stay under runs/. No external data or predictions entered
Ray training.

| Model | Parameters M | Macro exact % | Macro paired % |
|---|---:|---:|---:|
| Frozen Ettin + lookup | 16.80 | 19.44 | 6.94 |
| [Paraphrase MiniLM L3](https://huggingface.co/sentence-transformers/paraphrase-MiniLM-L3-v2) + lookup | 17.39 | 40.28 | 27.78 |
| [All MiniLM L6](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) + lookup | 22.71 | 26.39 | 13.89 |
| Ray v9.1 | 16.83 | 35.65 | 21.30 |
| Ray v9.2 | 16.83 | 34.03 | 21.30 |
| Ray v9.3 | 16.83 | 58.33 | 49.07 |

No claim of superior backbone quality. Supervision, bank size, inference
and initialization differ. v9.1 has seven slots and unconstrained decoding.
Only v9.2 versus v9.3 holds the parser and update budget fixed. Frozen lookup
latencies and calibration not measured.

## Cost and reproducibility

16,833,686 total parameters, 2,266,774 updated. H100 80 GB HBM3 optimization
21.15 / 20.75 / 20.53 s across seeds. Peak allocated tensors 484.39 MiB.
Modal monthly summary after completion showed $0 billed. No isolated invoice.
Apple M1 CPU FP32 one thread, seed 17, 20 warm-ups, 256 single requests
including tokenization and mask execution, cycling fresh prompts. Median / p95
in ms for v9.1 2.15 / 2.33, v9.2 2.19 / 3.07, v9.3 1.98 / 2.11.
One session, no speedup claim. All use the local v9 Executor and .ettin.

```sh
python -m experiments.ray93_data
# Verify free credits and zero workspace spend cap first
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray93
mkdir -p checkpoints/ray-v9.3
cp -n runs/ray93-model/* checkpoints/ray-v9.3/
python -m experiments.ray93_eval
python -m experiments.ray93_diagnosis
python -m experiments.ray93_neighbors --download
python -m experiments.ray93_neighbors
```

## Next decision

1. v9.4 at 17M. Build paired positive and negative rules with the same
   ordinals. Contrast “only X and Y qualify”, “exclude X and Y”, “at least
   one” and “exactly one”. Include overlapping sets where OR and XOR differ.
   Keep every existing family in replay. Separate tests for missing operands,
   wrong operator and wrong negation scope. Compare slot loss alone with
   an auxiliary loss on the four truth values. Keep a direct-mask control.
2. Lock a blind set of human-written rules before iterating. Target at least
   200 independent pairs across 10 unseen constructions. Track paired exact,
   worst family, invalid/empty masks, seed spread and latency. Reject changes
   losing over 2 pp legacy macro. Do not select the best seed.
3. If two controlled 17M runs plateau below 80% paired, compare 17M and 68M
   from matched base checkpoints with identical training stages and data.
   Also compare 17M with more steps at equal compute. Promote 68M only if it
   gains at least 5 pp paired, paired interval excludes zero and target CPU
   latency fits deployment. Otherwise keep 17M. The older [v6.3 study](NANO_V63.md)
   used another contract and cannot settle this question. Test the winning
   parser with Prism separately before promoting it beyond Playground.
