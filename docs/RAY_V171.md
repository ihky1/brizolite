# brizolite Ray Nova-17.1 · Deep Decision Transfer

## Protocol locked before training

Primary endpoint is adaptive Choice macro accuracy versus a fresh run of Nova-17 on 480 new scenarios in six equal synthetic families. Average within each triple of original question, paraphrase and changed fact. Bootstrap whole triples within families 5,000 times. Also report paired correctness, flips, all-three accuracy, calibration, the previous 640 retention cases and the same 1,000 S1MB cases. Compare KnowLine locally. Use only archived public Jev metrics on shared S1MB tasks. No Jev requests or supervision. No target labels from evaluation go to Modal.

1. Start from the original Qwen3.5-4B BF16 text path. Train rank-16 LoRA with scale 2 inside the final full attention block on query, value, output and all three MLP projections. Use direct letter scores. Nova-17's frozen residual head runs separately as control.
2. Use 65% gold CE with 35% distillation at temperature 2 from equal parts KnowLine Gen5.5 (two reads) and Perplexity Flash 1.3 (single text marker with noncausal full attention). Keep Nova-17's additional Brier and ordinal losses.
3. Reread Score and requests with a calibrated top-two probability gap below .55. Measure one read, two reads and this fixed policy on shared weights.
4. Use 16,384 training examples including Nova-17's 6,144 plus 2,560 Choice examples each from SciQ, CoLA, QQP and SST-2. Train one shuffled epoch in length buckets of 32 with random single or double views, AdamW 0.00008. Seed 17.
5. Fit temperatures separately per type and mode on 512 reserved examples. Fit the gate with the once temperatures. No evaluation tuning.
6. Generate independent handoff, permit exception, departure, codebook, Ukrainian intent and stock cases with seed 17101. These are narrow probes with repeated templates. Cases vary names or values and include identifiers. They do not establish open-domain understanding.

[Data generator](../experiments/ray171_data.py) · [Data hashes and licenses](../checkpoints/ray-v17.1/data.json) · [Model revisions](../checkpoints/ray-v17.1/models.json) · [Prior protocol and S1MB provenance](RAY_V17.md). One H100 job on ihky1, 1,700 s timeout, no retries, $4 reserved from $30 free credits with confirmed $0 spend cap. Experimental weights for research only given mixed source licenses including SciQ CC BY-NC.

## Decision

Keep Nova-17 as the reference. Nova-17.1 adaptive lost 37 correct decisions out of 1,440, or 2.57 percentage points (paired 95% interval −3.54 to −1.60). The fixed two-read student lost only five (−0.35 points, −0.97 to +0.28). The difference between policies accounts for 32 of the 37 lost decisions. This is a joint training experiment. It cannot isolate the contributions of LoRA, data, removing the residual head or the two teachers.

[Scorer](../experiments/ray171_eval.py) · [Metrics and paired intervals](../checkpoints/ray-v17.1/metrics.json) · [Predictions](../checkpoints/ray-v17.1/predictions.json) · [Training and timings](../checkpoints/ray-v17.1/training.json) · [Adapter](../checkpoints/ray-v17.1/adapter.safetensors) · [Checksums](../checkpoints/ray-v17.1/checksums.json)

## Independent probes

All requests received an answer. Accuracy uses 1,440 decisions. Other columns use 480 scenarios. Both phrasings and both facts require two correct answers. Flip counts a change when only the wording changes. Uniform chance is 33.33%, the per-family majority position reaches 35.69%.

| Model | Accuracy | Both phrasings | Both facts | All three | Flip ↓ |
|---|---:|---:|---:|---:|---:|
| Nova-17 | 94.24% | 90.42% | 91.67% | 88.33% | 5.63% |
| 17.1 once | 88.68% | 82.50% | 83.13% | 73.96% | 12.71% |
| 17.1 twice | 93.89% | 90.21% | 89.58% | 87.50% | 5.42% |
| 17.1 adaptive | 91.67% | 85.00% | 89.17% | 81.88% | 9.58% |
| KnowLine Gen5.5 | 100% | 100% | 100% | 100% | 0% |

| Family, 240 decisions each | Nova-17 | Adaptive | Twice | KnowLine |
|---|---:|---:|---:|---:|
| Object handoff | 100% | 96.67% | 100% | 100% |
| Permit exception | 100% | 100% | 100% | 100% |
| Schedule | 90.83% | 78.75% | 88.33% | 100% |
| Codebook | 97.08% | 98.75% | 98.75% | 100% |
| Ukrainian request | 100% | 100% | 100% | 100% |
| Inventory | 77.50% | 75.83% | 76.25% | 100% |

KnowLine handled every intervention. That ceiling limits the test's usefulness for ranking strong models. Templates reuse the same operations and often vary irrelevant details. For instance, Ukrainian cases change the order number while keeping the same two intents. Intervals measure sampling within templates, with one seed. They cannot establish general language proficiency. A stronger follow-up would use independently authored requests with changing rules, distractors and multi-step updates.

## Matched benchmarks

| Model | S1MB Choice ↑ | Noul Brier ↓ | Score MAE ↓ | Retention ↑ |
|---|---:|---:|---:|---:|
| Nova-17 rerun | 65.17% | .19365 | .10187 | 83.28% |
| 17.1 once | 57.83% | .21711 | .15012 | 80.78% |
| 17.1 twice | 63.83% | .18276 | .10561 | 83.28% |
| 17.1 adaptive | 62.67% | .19786 | .10561 | 82.81% |
| KnowLine local | 91.83% | .13845 | .08117 | 88.44% |
| Jev 1.13 public | 74.83% | .13172 | .07629 | — |

The ten-task panel has 600 Choice, 200 Noul and 200 Score cases. Retention uses 640 previous cases. Adaptive Choice trails the rerun by 2.50 points (−4.67 to −0.33). In BF16 with new batching, 16 of 1,640 Nova-17 and 12 KnowLine top labels differ from the archive, counting ordinal labels too. Archived Nova-17 Choice was 64.67%. Both local controls use their original weights. Jev has no measured score on our fresh or retention sets.

Calibration reduced adaptive Choice ECE from .1532 to .1390 but increased fresh ECE from .0358 to .0444. Fixed two-read Choice ECE was .1237 versus Nova-17's .1511. Flash and KnowLine matched 13,901 and 14,211 of 16,384 training labels respectively. No student training labels came from benchmark targets.

## Cost of rereading

The gate reread 41.85% overall, 62.90% on S1MB and 33.89% on fresh inputs. Of 952 fresh requests it skipped, a second read would have fixed 34 and spoiled two. Schedule errors account for 29 lost decisions against Nova-17. Inspecting both modes after evaluation explains failure modes without adjusting the threshold. In this implementation a reread runs the full repeated prompt after the first pass, without prefix reuse.

| Mode | p50 ms | p95 ms | Peak allocated GiB |
|---|---:|---:|---:|
| Nova-17 | 59.85 | 88.40 | 8.89 |
| 17.1 once | 64.61 | 80.06 | 8.79 |
| 17.1 twice | 60.83 | 91.92 | 8.92 |
| 17.1 adaptive | 113.87 | 160.11 | 8.93 |
| KnowLine | 70.72 | 103.49 | 8.97 |

Four warmups and 40 matched single S1MB requests per mode including device input construction through choice on one H100 80 GB. Prepared tokens exclude tokenization and network. Adaptive reread 24 of these 40 in the batched replay. The timing loop executed the actual gate per request. Cold start, eight-question latency and Jev latency were unmeasured.

[Modal run](https://modal.com/apps/ihky1/main/ap-T494CvnBDlmabvBHE6u3Y3) · [Usage](../checkpoints/ray-v17.1/usage.json). Training took 146.97 s of 715.90 s including downloads and evaluation. Peak training allocation was 12.18 GiB. Of 4,540,166,656 student parameters, 901,120 received gradients. Both teacher backbones had frozen weights.

## KnowLine beyond the ten-task slice

[Audit](../experiments/ray171_public.py) · [Task scores, coverage and leave-one-out ranges](../checkpoints/ray-v17.1/public.json) · [Public results snapshot](https://huggingface.co/datasets/hotchpotch/s1mb-result/tree/f30d776d891811c555a5546fb96acc3d791a7826) · [Submitter disclosure](https://huggingface.co/datasets/hotchpotch/s1mb-result/discussions/111)

All 137 common completed tasks for KnowLine Gen5.5 and Jev 1.13 receive equal weight within type. The public Choice metric is probability mass on the chosen label under the target distribution, equivalent to accuracy with one-hot labels. Noul uses Brier and Score uses normalized expected-score MAE. Lower errors are better. The first number in each cell is KnowLine, the second is Jev. Parentheses count tasks.

| KnowLine disclosure | Choice ↑ | Noul ↓ | Score ↓ |
|---|---:|---:|---:|
| All | 85.36% / 79.43% (57) | .0828 / .0888 (59) | .0945 / .1350 (21) |
| Related source or domain | 84.89% / 76.37% (42) | .0577 / .0765 (34) | .0765 / .1428 (14) |
| No declaration for this task | 86.65% / 88.00% (15) | .1170 / .1056 (25) | .1307 / .1194 (7) |

KnowLine wins 17 of 47 tasks without declared exposure and ties one. Its Choice accuracy stays high. The relative lead changes partly because Jev scores much higher on this mix. Removing UD-EWT alone reverses the small Choice gap. Removing NanoArguAna similarly changes which model leads on Score. The Noul deficit persists under every single-task omission. These groups differ in difficulty and size. Training disclosure cannot establish exact overlap, absence of exposure, or the causal effect of training. Jev lacks equivalent disclosure. The archived results use different serving stacks. Nova is evaluated on only ten of these tasks.

## Reproduction

Use the [Nova-17 source caches](RAY_V17.md) plus SST-2 from the pinned GLUE train split. Save the [Flash metadata](https://huggingface.co/api/models/perplexity-ai/pplx-decider-flash-v1.3/revision/aaccb835b1a2c7ebd23be1a78b0104c89f0a8f3d?blobs=true) as `runs/ray171/pplx.json` and that revision's tokenizer.json and chat_template.jinja under `runs/ray171/pplx/`. The single-question text packing follows [Perplexity's Apache-2.0 protocol](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3/tree/aaccb835b1a2c7ebd23be1a78b0104c89f0a8f3d/source/src/pplx_decider). Flash emits false first. Reverse this pair before mixing with KnowLine. Use the upstream readout weights and temperature, without remote Python code. The local implementation has no multi-question isolation or image path.

Run `python -m experiments.ray171_data` and `python -m experiments.ray171_public` in an isolated copy. The [bounded launcher](../experiments/modal_ray171.py) requires a separately verified credit budget, zero cap and unused volume. The [training code](../experiments/ray_v171.py) consumes only tokenized inputs, training and calibration labels. Copy verified files from the returned seed directory before running `python -m experiments.ray171_eval`. The [research loader](../experiments/ray171_predict.py) uses the Nova-17 single-decision API and Transformers 5.17 with the pinned Qwen files. Neither teacher is needed for inference. No changes to CLI or Inspector defaults.
