# Ray v9.5 · Hybrid Semantic Reasoning

## Pre-training lock

Primary: macro exact paired correctness on the three fresh synthetic
families in experiments/ray95_data.py (tickets, conditions, veto). Each
of 56 pairs requires both masks correct. All forced answers count.
Secondary: untouched SCONE Tangrams test for human transfer. Exact set of
positions affected by removal or swap. Filter to English commands explicitly
naming all affected ordinals in 1–4, discard duplicates and odd leftovers.
Pair distinct commands by operation and position set. They are equivalent
for this projection, not necessarily in full meaning. Report family counts,
coverage and unhandled commands. No tuning on test. No guarantee of author
separation. Human logic instructions remain a separate roadmap milestone.
Other retention panels from v9.3/4. Use v9.4 parser and direct as controls.
Three seeds 17/29/43, paired bootstrap over unordered operand groups per
family (5,000 resamples after seed averaging). Same v9 Executor parent and
training schedule as v9.4, five epochs of 500 batches of 128. No promotion
if legacy macro drops >2 pp or blind paired accuracy fails to improve.

Both new arms use the v9.4 parser loss and 0.5 times direct loss with a
shared encoder. Hybrid adds 0.5 times mean squared disagreement of four
marginals for the short synthetic quartets only. Independent is identical
without that term. Forced decision uses the parser unless weakest bit
confidence ≥0.90 and weakest decoded token probability <0.60, including
PAD. Selective mode abstains unless both masks agree and those minima are
≥0.75 and ≥0.60 respectively. Heuristics locked without tuning. Empty mask
is a valid prediction distinct from abstention. One H100 job, 1,200 seconds
maximum, zero retries, credit availability and $0 cap confirmed.

[SCONE, Long et al.](https://github.com/lil-lab/scone/tree/333cb2df91aa34ee527abc185198da3292406fe4/data)
CC BY-SA 4.0, modified into position labels. Alchemy train SHA256
dabf923a1c5390e2a0e5ea5a869cd687bad0ccb10a0e4bd12739c3c47a678976.
Tangrams test_sequences.json frozen before evaluation SHA256
257066240b9e03081ee06c5b0dfaa084c46bdf48b577e6d478c18e173005a9b3.
Train revision 95, 6,400 sampled human rows with replacement and 57,600
v9.4 synthetic rows. 23,091 normalized unique strings in total. rows.json
SHA256 1614c6f413269ead34bc67a975e6186f2dbff3144538b884c5a7f501f343ebcf.
Only training rows go to Modal. Upstream files stay in ignored runs/.

## Exploratory action diagnostic (defined before scoring)

Use [v9.2 one-step scenes](RAY_V92.md), the 48 tickets prompts applied to
descending volume and a specified vial. Three legal actions sampled with
seed 92, first matching action else first action, only problems with one
winning action. Compare v9.4 parser and v9.5 forced with identical Prism
v0.10 forecasts, reference rules, simulator states and first-action baseline.
Bootstrap over scenes. This secondary diagnostic concerns one-step action
selection, with shared rule templates. It is not a new Prism training run.

## Reproduction and interface

Use local .ettin, v9 Executor, v9.4 control checkpoints and [SCONE setup](PRISM_V08.md).
Keep Alchemy train.json and test.json under runs/prism08/. Place the pinned
data/tangrams/test_sequences.json at runs/ray95/test.json, dev_sequences.json
at runs/ray95/dev.json. The planning diagnostic also uses local Prism v0.10
and its dependencies. Use a fresh artifact directory for each rerun.

```sh
python -m experiments.ray95_data
python -m unittest discover -s tests -p test_ray95.py
# Confirm free credits and zero spend cap before running
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray95
mkdir -p checkpoints/ray-v9.5
cp -n runs/ray95-model/* checkpoints/ray-v9.5/
python -m experiments.ray95_eval
python -m experiments.ray95_plan
```

```python
from experiments.ray_v95 import Hybrid
model = Hybrid("hybrid", 17).restore(17)
row = model.predict(["finish first or third"])[0]
print(row["parser"], row["direct"], row["forced"], row["answer"])
```

A mask of 5 means first and third (bits 1 and 4). None in answer means
abstention. The compatibility method infer returns the forced prediction,
without a program trace, so callers needing abstention should use predict.
The parser and direct heads share the encoder, projection and training data.
Agreement is not independent confirmation. Consistency marginalizes over
216 short programs only on v9.4 quartets. The auxiliary direct predictor
uses four new attention queries and a binary readout. Neither reference
answers nor simulator states enter the normal inference path.

The 6,400 sampled Alchemy rows contain 1,430 distinct original strings.
Queries name one or two of the first four positions affected by a transition.
Filtering checks ordinals against action labels. No state or history is
provided to Ray. Selection removes implicit references and references from
the right. Training pairs need only name the same set, even if they request
different actions. Tangrams swaps use the two insertion positions after
removal, avoiding intermediate shifts in indexing. No text from that domain
enters training. The test checksum was locked before model training and
the scorer was developed with dev. This is a reproducible held-out split,
not a private leaderboard. All comparisons use seed-matched v9 parents.
The changes in supervision and architecture relative to v9.4 are bundled.
Only consistency is isolated by the independent control.

## Results

[Summary](../checkpoints/ray-v9.5/summary.json) · [Per-seed predictions](../checkpoints/ray-v9.5/predictions.json) · [Synthetic prompts](../checkpoints/ray-v9.5/prompts.json) · [Training](../checkpoints/ray-v9.5/training.json)

Percentages average over seeds then families equally. Paired requires both
exact masks. Primary uses 112 unseen strings, shared operations with v9.4,
and 6/4/4 unordered operand groups. Conditional intervals exclude variation
over seeds, authors and future templates. Per-family majority mask achieves
22.22% macro paired on these panels. Independent uniform draws over 16 masks
achieve 0.39% paired. A constant cannot react to a change in criterion.

| Panel | v9.4 parser | v9.4 direct | v9.5 hybrid | v9.5 no consistency |
|---|---:|---:|---:|---:|
| New synthetic paired | 8.33 | 11.81 | 12.27 | 10.88 |
| New synthetic exact | 25.35 | 31.60 | 28.01 | 23.84 |
| Tickets paired | 0 | 0 | 1.39 | 1.39 |
| Conditions paired | 25.00 | 31.25 | 35.42 | 31.25 |
| Veto paired | 0 | 4.17 | 0 | 0 |
| Human ordinal paired | 40.45 | 25.81 | 47.33 | 47.33 |
| Human ordinal exact | 44.98 | 39.87 | 53.34 | 52.57 |
| v9.4 paired | 6.25 | 13.43 | 9.72 | 11.81 |
| v9.3 paired | 83.33 | 71.30 | 83.33 | 82.41 |
| Legacy seven-family exact | 93.75 | 72.92 | 88.69 | 89.38 |
| Depth 4 exact | 100 | 12.50 | 77.08 | 79.86 |

Hybrid paired difference vs v9.4 parser +3.94 pp [−2.31, +8.10], direct
+0.46 pp [−4.40, +4.40], independent +1.39 pp [−3.24, +5.56].
No reliable primary improvement. Legacy fell 5.06 pp, so no promotion.
The hybrid parser alone scored 12.96% paired, its direct head 10.65%.
Forced fallback changed 19 of 336 predictions. Heads agreed 185 times and
were jointly wrong 111 times. Selective mode answered 122/336 (36.31%),
45 correct (36.89%). On human inputs it answered 607/1206 (50.33%),
79.90% correct. These selective figures pool all examples and seeds.
Raw direct bit Brier 0.3890 synthetic and 0.1295 human. No calibrated
probability of a whole program. Abstention does not certify correctness.

## Human data and failure analysis

402 of 4,000 commands (10.05%) eligible after filtering and pairing.
3,598 out of scope or excluded, no score inferred for those. 178 removals
and 224 swaps, 201 pairs. Hybrid exact 96.25% and 10.42%, respectively.
The filter effectively makes ordinal extraction solve the task: the lexical
control got 100%. This tests grounding of mentioned positions only. It
does not measure executing a swap, logical paraphrases by human authors
or 200 independent pairs of human-written rules. The latter remains open.

[Post-hoc probe](../checkpoints/ray-v9.5/probe.json),
`python -m experiments.ray95_probe`: on the same 224 swaps, ordinal spelling
normalization changed 91 queries and yielded 12.80% hybrid exact. Extracting
the two ordinals and rendering one fixed swap template yielded 0%, a pour
template yielded 100%, and a canonical OR yielded 100%. Input transformations
preserve the target positions, not the action meaning. Few distinct templates
repeat many times. This diagnoses sensitivity to context and does not
establish which word causes it. The next controlled study should separate
entity selection from action interpretation, hold out verbs and object
types, and include a lexical baseline and implicit references.

## Ray and Prism

[Planning](../checkpoints/ray-v9.5/planning.json): 899 starting scenes,
880 eligible, 51,464 decisions with shared prompts and scenes. Prism did
not return 53 of 2,697 forecasts. First action 33.84%, random 33.33%.
v9.4 parser + Prism 40.37%, hybrid + Prism 40.81%, +0.44 pp [0.42, 0.47]
conditional on these prompts and seeds, 5,000 resamples of scenes. Only
seed 29 improved. Hybrid with simulator transitions 42.43%, reference rule
with Prism 91.02%, both reference inputs 100% by construction. The larger
gap is in goal interpretation for this single-step task. No new Prism
training or standalone world-model metrics. See [roadmap](ROADMAP.md).

## Compute

NVIDIA H100 80 GB. Hybrid and independent 16,834,331 total / 2,267,419
trainable. v9.4 parser 16,833,686 / 2,266,774, direct 16,832,396 / 2,265,484.
Optimization seconds hybrid 30.38 / 31.65 / 30.04, independent 28.85 /
28.91 / 28.91. Peak allocated tensors 506,571,264 bytes. Monthly Modal
summary after completion showed $0 billed. Not a job-specific invoice.
Apple M1 FP32 single CPU thread, seed 17, 20 warm-ups, 256 batch-one
calls including tokenizer and decoding. Median/p95 ms: v9.4 parser
2.11/2.34, direct 2.10/2.38, hybrid 2.19/2.41, independent 2.14/2.27.
No latency measurement for the full cascade. No Jev parity claim.
