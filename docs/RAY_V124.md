# brizolite Ray Nova-12.4 · Adaptive World Reasoning

## Preregistered protocol

One seed 17, one H100 job in ihky1, 1200 s timeout, zero retries,
$1.92 envelope against a conservative $2.31 in remaining free credits
with confirmed zero spend cap. No paid Modal fallback. Separate TypeSafe
API budget under $1. Primary endpoint is all five text decisions correct
in a trajectory. Compare Nova-12.3 control and joint, Nova-12.4 adaptive,
feedback disabled and forced on, plus Jev 1.16 on the same 640 unique
synthetic prompts. Use eight held-out rule families for paired resampling.
Report step accuracy, calibration, retention, five-panel transfer and timing.
Gold current states and structured action indices are separate diagnostics.

Start at Nova-12.3 joint Qwen3-0.6B. One epoch of 12,000 trajectories
(132,000 rows including six resolved states and five histories), 24,576
Nova-12.1 replay rows and 24,576 aligned Core-11.1 synthetic rows with
35% archived Qwen3-4B-Instruct-2507 soft labels. Some replay overlaps
the teacher subset. No Jev supervision. See [parent](RAY_V123.md),
[teacher](RAY_V111.md), [replay](RAY_V121.md) and [generator](../experiments/ray124_data.py).

Canonicalize all four-variable functions under 24 argument permutations.
75 classes train, eight test. All depend on four inputs so no prior
three-variable table is equivalent. Operators and grammar are shared.
Contexts change from warehouse, college and library to festival, harbor,
clinic and airport. No direct claim about unrestricted human language.

## Matched text results

[Scores](../checkpoints/ray-v12.4/summary.json) · [Weights](../checkpoints/ray-v12.4/) ·
[Data fingerprints](../checkpoints/ray-v12.4/data.json) · [Jev responses](../checkpoints/ray-v12.4/jev.json)

| Model | Correct /640 | Complete /128 | Brier | ECE | Prior 640 | 12.2 set /640 | Panel macro ×100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Jev 1.16 | 632 | 120 | .0113 | .0240 | — | — | — |
| 12.3 control | 370 | 24 | .3206 | .2958 | 487 | 369 | 54.01 |
| 12.3 joint | 384 | 23 | .2759 | .2112 | 483 | 398 | 55.19 |
| 12.4 disabled | 533 | 64 | .1106 | .0482 | 425 | 396 | 51.29 |
| 12.4 forced | 553 | 70 | .0988 | .0366 | 426 | 400 | 52.80 |
| 12.4 adaptive | 554 | 70 | .0981 | .0355 | 421 | 399 | 52.28 |

All prompts scored. Adaptive gains 36.72 pp complete over joint
(95% paired bootstrap +18.75 to +56.25) and trails Jev by 39.06 pp
(−55.47 to −22.66). Macro falls 2.91 points versus joint [−4.84, −1.02].
5,000 resamples over eight rules for complete and matched items for
panels. One seed only. Domains correlate with initial flags. Avoid
interpreting domain effects as independent. No CLI promotion.

| Correct by update (%) | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Jev | 100 | 100 | 98.44 | 99.22 | 96.09 |
| 12.3 joint | 66.41 | 62.50 | 58.59 | 59.38 | 53.13 |
| 12.4 adaptive | 93.75 | 92.97 | 85.16 | 85.16 | 75.78 |

## What Prism contributes

On raw histories the gate learns whether a latent feedback correction
reduces absolute probability error. A soft training gate becomes a hard
0.5 decision at inference. It enabled feedback 635/640 times, changing
45 decisions versus disabled. The gain over always-on was one answer
and zero complete trajectories. Selectivity remains poor.

Separately, given the initial state and ordered slot flips, Prism feeds
its own predicted embedding into the next step. It scores 509/640
(53 complete) versus 333/640 (22) for 12.3. Shifting every action by one
slot still scores 493/640 (51). Repeating the gold initial decision
scores 462/640. Action grounding is weak. These structured forecasts
are separate from the text gate and have no matched Jev result.

With resolved state descriptions the adaptive model gets 636/640 and
125 complete. A post hoc [inventory parser](../experiments/ray124_updates.py)
applies explicit Add/Remove commands without labels. It reproduced every
resolved input byte for byte, allowing reuse of the exact logits.
This changes the pipeline and only handles the fixed command grammar.
Jev did not receive this preprocessing. No claim of superiority.

## Runtime and reproduction

[Training](../checkpoints/ray-v12.4/training.json) · [CPU audit](../checkpoints/ray-v12.4/audit.json).
H100 80 GB, 596,049,920 frozen plus 1,755,139 trained (597,805,059 total).
3,768 updates in 429.04 s, timed worker stage 507.41 s, peak allocated
23.82 GB. Modal metered $0.65916 covered by credits, $0 billed.
Decision p50/p95 milliseconds after five warmups, 20 measured batches,
excluding string tokenization, structured rollouts and optional parser.

| Model | Batch 1 | Batch 8 |
|---|---:|---:|
| 12.3 control | 29.91 / 40.25 | 28.10 / 36.28 |
| 12.3 joint | 28.31 / 28.63 | 27.94 / 28.20 |
| 12.4 disabled | 28.64 / 28.85 | 28.44 / 28.70 |
| 12.4 forced | 30.48 / 31.14 | 28.61 / 33.74 |
| 12.4 adaptive | 28.74 / 29.06 | 28.63 / 28.84 |

Jev used 640 independent [Noul requests](https://docs.typesafe.ai/api/system-one.md)
and 228,222 input tokens (about $0.0048 at the [introductory price](https://docs.typesafe.ai/models.md)).
Network p50/p95 215.29/314.10 ms, incomparable to GPU-only timing.
Mac CPU matched all 80 sampled text and 80 rollout decisions.

Run experiments.ray124_data with the previous token pack. For a new
authorized free-budget run use experiments.modal_ray124 and copy verified
results to checkpoints/ray-v12.4. Use experiments.ray124_eval offline
with cached probabilities, then experiments.ray124_audit. A fresh API
run is optional and separate. The teacher cache is inherited, so no
isolated effect of fresh distillation or any individual data change.
