# brizolite Ray Nova-13 · Factorized Semantic Reasoning

## Protocol before training

Seed 17. One bounded H100 job, 480 s maximum, no retries. Reserve
$0.768 within the confirmed free floor of $0.89 in ihky1, zero spend
cap. Separate TypeSafe API budget under $1. Primary endpoint is exact
four-answer groups on 160 new public contexts. Report 5,000 paired
bootstrap resamples within task, individual and paired accuracy,
calibration, retention, latency and 40 separate synthetic fact × question
groups. Keep all test labels and ordering local. No training on Jev.

Freeze the Nova-12.7 invariant Qwen3-0.6B adapter. Fit new heads to cached
features. Compare unchanged parent, joint correction, fully separated
state and criterion encoders with shared weights, and hybrid residual
correction (primary Nova-13). Evaluate no-polarity and no-pair-loss
ablations. No model selection on test. Six epochs over 2,008 augmented
training groups from the four earlier skills and 768 generated fact
groups with repeats. Test prompts are not used in fitting.

## Architecture

One frozen Qwen3-0.6B backbone with the Nova-12.7 invariant adapter
encodes the context and question independently. Eight context segments
and four question segments plus their EOS vectors are projected to
128 dimensions. Four attention heads use question queries against
context keys and values. The scorer sees the resulting evidence,
question and elementwise interaction. A question-only head predicts
whether to reverse that score. The sign is a soft multiplier. The
hybrid adds a residual joint correction and the prior's joint logit,
requiring three backbone evaluations without caching.

Polarity targets indicate template direction. This is weak supervision
for intent. Two questions about different owners both count as direct.
All variants train on the same labels. The no-pair arm removes only the
grouped ranking and paraphrase penalties, retaining the group examples.
The no-polarity arm removes the sign head and its auxiliary loss.
Ablations vary parameter counts. Shared backbone weights stay frozen
even when separate. This does not test end-to-end retraining.

## Results

[Scores](../checkpoints/ray-v13/summary.json) · [Weights](../checkpoints/ray-v13/) ·
[Jev 1.16](../checkpoints/ray-v13/jev.json) · [Data hashes](../checkpoints/ray-v13/data.json)

Each public context has two direct formulations and two reversed
formulations. Exact requires all four decisions to be correct.
The synthetic counterfactual column uses distinct fact × criterion
squares. No missing decisions. All models receive raw text.

| Model | Public /640 | Exact /160 | Synthetic /160 | Synthetic exact /40 | Prior 12.7 /640 | Prior 12.5 /640 |
|---|---:|---:|---:|---:|---:|---:|
| Jev 1.16 | 549 | 120 | 160 | 40 | — | — |
| Nova-12.7 rerun | 395 | 36 | 160 | 40 | 409 | 523 |
| Joint correction | 378 | 19 | 159 | 39 | 420 | 518 |
| Separate only | 322 | 5 | 80 | 0 | 315 | 344 |
| Hybrid without polarity | 377 | 22 | 160 | 40 | 398 | 511 |
| Hybrid without pair losses | 351 | 14 | 160 | 40 | 368 | 480 |
| **Nova-13 hybrid** | **339** | **14** | **160** | **40** | **367** | **481** |

Relative to parent, hybrid loses 13.75 pp exact [−20.63, −6.88]
and 8.75 pp accuracy [−13.28, −4.06]. Versus Jev, exact is down
66.25 pp [−73.75, −58.75]. Hybrid accuracy trails joint by 6.09 pp
[−9.69, −2.50] and no-polarity by 5.94 pp [−9.84, −2.19].
Paired 95% intervals capture context variation only. One seed.
The parent rerun differs by one answer on its original 12.7 panel
(409 vs 408 previously) under changed batch composition.

| Model | Bank /160 | BoolQ | PAWS | SST-2 | Both paraphrases /320 | Agreement % | Flip % | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Jev | 123 | 143 | 137 | 146 | 262 | 92.19 | 89.06 | .103 | .028 |
| Parent | 94 | 98 | 106 | 97 | 153 | 72.19 | 49.06 | .240 | .084 |
| Hybrid | 84 | 89 | 85 | 81 | 140 | 81.56 | 32.19 | .320 | .263 |

Higher agreement conceals more consistently wrong answers. The sign
head detects 320/320 direct questions and only 63/320 reversed questions.
An inventory of common phrasings cannot establish general understanding.
The synthetic control saturates for the parent and cannot demonstrate
an improvement. Keep previous CLI defaults.

## Runtime and reproduction

[Training](../checkpoints/ray-v13/training.json) · [Mac audit](../checkpoints/ray-v13/audit.json).
H100 80 GB, 16.64 s shared feature cache, 55.10 s timed worker stage,
2.20 GB peak allocated. Frozen 597,328,129 parameters including existing
adapter and head, plus 517,251 trainable for hybrid (597,845,380 total).
The separate path bypasses the prior head. Six epochs, 2,082 updates per
arm. Single-request p50/p95 milliseconds over 30 examples following
five warmups excluding string tokenization, without feature reuse.
No claim of a speedup for the control measured after parent.

| Arm | Trainable | Training s after cache | p50 / p95 ms |
|---|---:|---:|---:|
| Parent | 0 | — | 36.18 / 44.62 |
| Joint | 131,329 | 3.52 | 27.78 / 27.99 |
| Separate | 385,922 | 7.02 | 59.13 / 73.11 |
| No polarity | 508,930 | 6.59 | unmeasured |
| No pair | 517,251 | 6.32 | unmeasured |
| Hybrid | 517,251 | 7.52 | 81.98 / 83.14 |

Modal metered about $0.086, billed $0. Jev used 260,854 input tokens
(about $0.0055 at [introductory pricing](https://docs.typesafe.ai/models.md)).
Network p50/p95 210.81/271.21 ms, incomparable to isolated GPU timing.
Mac CPU reproduced 20/20 sampled decisions.

[Generator](../experiments/ray13_data.py) uses the [same public revisions
and source terms](RAY_V127.md), excluding previous 12.7 contexts and the
known-task documents selected in 12.5. No raw public texts redistributed.
Run experiments.ray13_data with earlier local data, then experiments.ray13_eval
with saved results and experiments.ray13_runtime for CPU verification.
Evaluation uses cached Jev answers without a new API charge.
No interactive test or production release.

## Post hoc diagnostics

[Sign intervention](../checkpoints/ray-v13/diagnostic.json) preserves
the multiplier magnitude but supplies the correct direction from the
test template. Separate accuracy went from 322 to 319/640 while exact
groups jumped from 5 to 74/160. Of 160 groups, 71 became entirely wrong
and 74 entirely correct. A consistent answer can still rest on a wrong
factual judgment. On a systematic CPU subset of 40 groups (ten per task),
the hybrid went from 78 to 68/160. Correcting polarity alone did not rescue
either model. These interventions use information unavailable at inference.

[Paired scoring](../checkpoints/ray-v13/pairs.json) instead compares the
probabilities for opposite questions, accepting only the higher one.
It uses known pair membership, not gold answers. No ties occurred. It
requires both questions, so it is a separate task, not a single-query gain.

| System | Independent /640 | Paired /640 | Exact paired /160 |
|---|---:|---:|---:|
| Nova-12.7 | 395 | 438 | 92 |
| Nova-13 hybrid | 339 | 398 | 69 |
| Jev | 549 | 562 | 137 |

Reproduce with experiments.ray13_diagnostic and experiments.ray13_pairs.
Next test learned relative scoring with automatically generated alternatives
on fresh contexts, measuring both the generator's semantic errors and cost.
