# brizolite Ray Nova-12.3 · Causal World Reasoning

## Protocol before training

Seed 17. Start both arms at Nova-12.1 LoRA for Qwen3-0.6B, preserving
its tokenizer and binary interface. Compare against both Nova-12.2
adapters and archived Jev 1.16 (original 640 only). One H100, no retries,
1,200 seconds maximum, reserve $1.92 from at least $2.88 remaining
on ihky1 with confirmed zero spend cap. No live API billing.

Primary outcome is exact correctness of the initial decision and all
four interventions for 384 scenes, resampled over 12 unseen ordered
truth tables. Shared operators, vocabulary and permutations can recur.
Compare text-only evaluation of five states with forecasting from the
first alone. Action slots flip the first, second or third rule variable
or an unrelated flag, in canonical variable order independent of display.
The action contract is structured. No parsing of free-form edits.
Secondary outcomes include the two prior 640 decision sets, five-panel
macro, Brier, ECE, consistency, changed states and latency. One seed.
No general language claims. All evaluation labels stay local.

Both arms use 56 unique three-variable truth tables with all eight inputs,
32 contexts each and five states (71,680 rows), plus all 24,576 Nova-12.1
replay rows. See [source licenses and parent](RAY_V121.md) and
[generator](../experiments/ray123_data.py). Replay combines supervised
loss with preservation of the parent's soft decisions. Control has no
simulator. Joint training predicts future embeddings and outcomes,
penalizes action swaps and encourages unchanged outcomes to agree.
Disable latent feedback at evaluation for a within-checkpoint ablation.

## Results

[Scores and confidence intervals](../checkpoints/ray-v12.3/summary.json) ·
[Runtime](../checkpoints/ray-v12.3/training.json) · [Data](../checkpoints/ray-v12.3/data.json) ·
[CPU reconstruction](../checkpoints/ray-v12.3/audit.json)

Each row below reads each resulting state independently. Exact requires
all five decisions. The original and 12.2 columns are correct answers
out of 640 each. Only the original prompts have archived Jev measurements.

| Model | Exact /384 | Correct /1920 | Original | 12.2 | Five-panel macro ×100 |
|---|---:|---:|---:|---:|---:|
| Jev 1.16 | — | — | 640 | — | — |
| Nova-12.1 | 110 | 1356 | 499 | 385 | 56.47 |
| Nova-12.2 | 86 | 1320 | 489 | 375 | 55.57 |
| Nova-12.2 + Prism | 75 | 1261 | 454 | 390 | 56.69 |
| Nova-12.3 control | 356 | 1884 | 487 | 369 | 54.01 |
| Joint training, feedback off | 353 | 1882 | 482 | 400 | 55.26 |
| Joint training, feedback on | 350 | 1878 | 483 | 398 | 55.19 |

Joint gains 62.50 pp exact over parent [40.36, 80.21] but loses
1.56 pp versus control [−8.85, 4.95]. Macro versus parent −1.28 points
[−3.12, 0.59]. Bootstrap over 12 tables for exact and matched items
for macro, 5,000 draws each. Control/joint Brier 0.0153/0.0166 and ECE
0.0142/0.0117 on the new states. All inputs scored. Full panels and
retention of paired answers are in the scores file.

Post hoc, nine of twelve tables match training after permuting variables.
For the remaining three, parent solves 57/96, both 12.2 variants 32/96
and 33/96, control 79/96, joint without feedback 88/96 and joint with
feedback 67/96. This small slice suggests testing selective feedback on
new rules. Repeated states are deliberate (768 distinct prompts in 1,920
rows, 28,672 in 71,680 training rows). Avoid treating them as independent.

## Can Prism forecast from one observation?

The simulator projects the last token into four 64-dimensional plans.
A shared residual decoder predicts each intervened embedding. A separate
readout of the four plans adjusts the current decision. Training combines
answer supervision, detached embedding targets, action matching against
all four targets and consistency for stable answers. The feedback branch
uses latent plans directly, without feeding decoded text back into Qwen.

| One-pass strategy | Future accuracy /1536 (%) | Changed /520 (%) | Stable /1016 (%) | Exact /384 |
|---|---:|---:|---:|---:|
| Keep current decision | 64.84 | 1.54 | 97.24 | 57 |
| Cyclically swap forecasts | 60.68 | 41.15 | 70.67 | 71 |
| Prism | 74.35 | 61.35 | 81.00 | 104 |

Swapping predictions lowers exact by 8.59 pp [0.52, 16.93]. Irrelevant
edits preserve the predicted answer 99.48% of the time. Latent MSE 0.0900
beats mismatched actions (0.1153) but copying is better (0.0757).
Use Prism as a research forecaster. Keep feedback optional and retain
the prior CLI defaults. No evidence of unrestricted causal reasoning.

## Runtime

H100 80 GB, 423.82 s timed worker stage, 23.69 GB peak allocated.
Both arms trained for 1,280 steps, 142.68 s control and 142.84 s joint.
596,049,920 frozen parameters plus 1,278,209 trained in control
(597,328,129 total) or 1,689,474 in joint (597,739,394 total).
Modal metered about $0.56 with $0 billed. Decision latency below in
ms p50/p95, five warmups then 20 samples per batch, excluding tokenization
and separate forecast scoring.

| Variant | Batch 1 | Batch 8 |
|---|---:|---:|
| 12.1 | 29.77 / 30.31 | 29.55 / 31.14 |
| 12.2 | 31.09 / 32.03 | 31.31 / 41.46 |
| 12.2 Prism | 28.81 / 29.93 | 29.18 / 29.88 |
| Control | 29.45 / 31.03 | 29.43 / 29.71 |
| Joint | 30.58 / 32.26 | 31.34 / 32.06 |

Mac CPU matched GPU for 24/24 initial decisions per arm and 96/96
forecasts. Use experiments.ray123_data with the previous token packs,
experiments.modal_ray123 within a verified budget, then copy verified
results to checkpoints/ray-v12.3 before running experiments.ray123_eval
and experiments.ray123_audit. Nova.predict returns probabilities for
the current decision followed by the four fixed edits in joint mode.
