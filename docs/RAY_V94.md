# Ray v9.4 · Semantic Logic

## Locked protocol

Primary endpoint: macro fraction of pairs with both masks correct across
three new template families (lists, overlapping sets, negation scope).
Same English four-place contract, familiar operands and operations. Controls
v9.3, same v9.4 parser without semantic penalty (slots), direct four-bit
classifier without program decoding. Secondary: v9.3 transfer and legacy
retention, paired flip, all-seed agreement, exact masks, CPU p50/p95.
Reject for promotion if legacy macro falls by more than 2 pp. Report
conditional paired bootstrap over operand sets within each family, 5000
draws after averaging seeds 17/29/43. Same parent v9 Executor for all runs.

Own synthetic generator experiments/ray94_data.py seed 94. 64,000 rows,
33,975 distinct strings. rows.json SHA-256
`d62983f20e7dabb04d452c87f63d43746e8716c98b3e1f1092723c617d40521e`.
Half v9.3 replay. Half matched quartets with two paraphrases each of two
different rules on identical operands. Five epochs, 2500 batches of 128 per
arm and seed, one H100 job up to 1200 s, no retries. Free credits and $0 cap
confirmed for this workspace. No CLI, Inspector or Playground default change.

## What is compared

The v9.4 parser keeps the v9.2 constrained postfix decoder. The slots
control has the same weights at initialization for a matched seed. It
learns the token targets without the extra final-answer loss. Direct
predicts four inclusion logits using four slots of the same network and a
binary loss. It never needs a program to answer. Its targets are generated
from the same truth masks. It has a smaller output layer.

All arms add 0.3 times the mean squared distribution distance on paired
phrases. For new quartets, a hinge term with weight 0.1 and margin 0.5
discourages identical predictions for different rules with the same
operands. It compares the first example of each pair using the maximum
squared distance across slots. Direct uses a single four-dimensional vector.

For new rows only, parser adds 0.12 times the negative log probability of
the correct four-bit result, averaged across the entire batch. Compute the
distribution over 216 candidate programs (six operands on each side and
six operation patterns), then sum probability across equivalent programs.
E.g. first OR second and second OR first both select places 1 and 2.
This is a training surrogate for short expressions. It does not enumerate
all possible eleven-slot programs. The test decoder has no candidate bank.

## Test design

112 new synthetic instructions, 56 paraphrase pairs, 28 quartets. The two
pairs in each quartet share the operands but must produce different masks.
Lists test inclusion vs exclusion. Overlap contrasts intersection with XOR
on an ordinal and a two-place set containing it. Scope contrasts A AND
(NOT B) with NOT (A AND B), including legitimate empty answers. Independent
set-based checks cover the masks. No exact collisions with parser training
corpora v9.1–9.4 after normalizing case and terminal punctuation. This
does not control for foundation pretraining. Familiar words and structures
recur. Best constant mask per family gives 16.67%, 25%, 25% exact and
paired. Independent uniform guessing over 16 masks gives 6.25% exact,
0.39% paired. A constant cannot solve a complete quartet.

A pair requires both paraphrases to produce exactly the desired subset.
A quartet requires all four answers. The main score gives equal weight
to each family. Conditional intervals resample only 6, 4 and 4 unordered
operand groups per family. Repeated templates, overlapping operands and
training variation limit generalization. These intervals do not describe
uncertainty over new authors or domains.

## Reproduction

Use local .ettin and Executor v9 for all seeds, plus the v9.3 parsers.
Run in a fresh checkout without overwriting existing research artifacts.

```sh
python -m experiments.ray94_data
python -m unittest discover -s tests -p test_ray94.py
# Confirm remaining credits and zero workspace spend cap first
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray94
mkdir -p checkpoints/ray-v9.4
cp -n runs/ray94-model/* checkpoints/ray-v9.4/
python -m experiments.ray94_eval
```

## Results

[Summary](../checkpoints/ray-v9.4/summary.json) · [Predictions](../checkpoints/ray-v9.4/predictions.json) · [Test prompts](../checkpoints/ray-v9.4/prompts.json) · [Training](../checkpoints/ray-v9.4/training.json)

| Macro %, three seeds | v9.3 | v9.4 parser | Slots | Direct |
|---|---:|---:|---:|---:|
| New paired, primary | 2.08 | 6.25 | 6.94 | 13.43 |
| New exact | 14.70 | 25.69 | 25.00 | 38.54 |
| Lists paired | 0 | 0 | 0 | 2.78 |
| Overlap paired | 6.25 | 18.75 | 18.75 | 33.33 |
| Scope paired | 0 | 0 | 2.08 | 4.17 |
| Full quartet | 0 | 0 | 0 | 1.39 |
| Changed answer across paraphrases | 46.99 | 77.55 | 70.14 | 80.09 |
| Agreement across all seeds | 48.61 | 60.07 | 54.17 | 18.75 |
| Previous v9.3 transfer paired | 49.07 | 83.33 | 83.33 | 71.30 |
| Previous v9.3 transfer exact | 58.33 | 83.33 | 83.33 | 81.48 |
| Legacy seven-family exact | 91.82 | 93.75 | 93.75 | 72.92 |
| Depth 3 exact | 100 | 100 | 100 | 45.83 |
| Depth 4 exact | 100 | 100 | 100 | 12.50 |

Parser minus v9.3 on new pairs +4.17 pp [2.78, 5.56]. Against slots
−0.69 pp [−3.47, 3.47], no demonstrated benefit from the additional
mask loss. Against direct −7.18 pp [−10.88, −3.24]. Direct loses 18.90 pp
legacy exact vs v9.3, exceeding the allowed drop. The parser gain comes
entirely from overlap and agreement between paraphrases deteriorates.
No default promotion. No causal attribution to contrast training alone.

[Exploratory wording check](../checkpoints/ray-v9.4/probe.json),
`python -m experiments.ray94_probe`: hold all 112 programs fixed and
substitute familiar templates. All three new arms reach 100% in every
seed. 91 prompts are exact training repeats. This is a fit diagnostic,
not transfer evidence. Before scaling, collect independently written
paraphrases and counterexamples and lock evaluation by author. Compare
against a shared encoder with both heads. Keep the two heads' answers
visible separately to measure when disagreement warrants abstention.

## Resources

H100 80 GB, 16,833,686 total / 2,266,774 updated parameters for parser
and slots. Direct 16,832,396 / 2,265,484. Optimization seconds in seed
order: parser 27.46 / 26.35 / 26.04, slots 25.10 / 25.01 / 24.74, direct
25.32 / 24.74 / 25.77. Peak allocated tensors 506,553,856 bytes.
Monthly Modal summary after completion showed $0 billed, covered by credits
and network allowance. No job-specific invoice.

Apple M1 FP32 single CPU thread, seed 17, 20 warm-ups, 256 batch-one calls
cycling through the new prompts, including tokenization and execution.
p50/p95 milliseconds: v9.3 2.07/2.23, parser 2.08/2.26, slots 2.09/2.30,
direct 2.01/2.21. One session. Direct raw per-position Brier 0.2673 macro
over families. Parser and slots emit sets without calibrated probabilities,
so calibration is unmeasured. No Jev, OpenJev or Prism comparison in this run.
