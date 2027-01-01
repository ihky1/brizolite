# brizolite Ray Nova-16.1 · Knowledge Preservation

## Protocol before training

Primary endpoint is macro accuracy on 640 fresh English decisions in eight equal blocks. Compare the combined head to a rerun of [Nova-16 4B](RAY_V16.md) and Jev 1.16 Choice. Report 5,000 within-block paired resamples, 95% intervals, calibration, changes to previously correct decisions and retention on 2,560 previous decisions. Keep the 640 synthetic cases separate. One seed (17), one H100 job on ihky1, zero retries, zero spend cap and 730 s timeout. Reserve $1.168 against the conservative $1.29 remaining floor.

1. Keep the frozen [4B checkpoint and rank-eight adapter](../checkpoints/ray-v16/). Fit a 256-unit residual head on the final token with corrections clipped to ±2 logits. One forward pass, no thinking or generation.
2. Use 100,000 decisions and 2,048 separate calibration examples. Reuse 88,000 from the [Nova-15 mix](RAY_V15.md) with its fixed label order per example. Three epochs, AdamW at 0.0003, batch size 512. The backbone stays frozen throughout.
3. Distill [Qwen3-8B](../checkpoints/ray-v16.1/teacher.json) on the first 16,384 training prompts, including all focus examples. Blend 35% soft cross-entropy at temperature two, scaled by four, with 65% gold. The larger teacher is used only during training.
4. Penalize drift from Nova-16 on training examples it got right with twice the forward KL divergence. Cross gold vs distillation with penalty on vs off. Same initialization and batch order. Preselect combined.
5. Add 2,200 TweetEval irony, 4,800 WiC sense and 5,000 WinoGrande reference examples from training splits. Hold out different texts. Evaluate on those three families plus COPA, PIQA, HellaSwag, Social IQa and OpenBookQA. COPA is new to this panel series. Treat the rest as new examples of familiar tasks.
6. Match Jev and Ray by context, question and shuffled options. No Jev supervision. Only training and calibration labels go to Modal. [Manifest](../checkpoints/ray-v16.1/external.json) · [Packed hashes](../checkpoints/ray-v16.1/data.json) · [Jev results](../checkpoints/ray-v16.1/jev.json).

## Findings

**The combined recipe did not establish a general gain.** It corrected 10 mistakes and lost nine correct answers on the fresh panel. The paired change was +0.16 percentage points (95% interval −1.09 to +1.41). It trailed Jev by 18.75 points (−22.34 to −15.31). On the older panel it corrected 26 and lost 31 (−0.20 points, −0.74 to +0.39).

| Method | New / 640 | New % | Fixed / lost vs Nova-16 | Focus % | Other % | Older % | New ECE10 % ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nova-16 | 452 | 70.63 | — | 56.67 | 79.00 | 74.30 | 6.38 |
| Gold | 467 | 72.97 | 53 / 38 | 64.58 | 78.00 | 75.20 | 3.34 |
| Distill | 456 | 71.25 | 24 / 20 | 59.17 | 78.50 | 74.30 | 4.65 |
| Protect | 456 | 71.25 | 12 / 8 | 59.58 | 78.25 | 74.65 | 2.30 |
| Nova-16.1 combined | 453 | 70.78 | 10 / 9 | 57.50 | 78.75 | 74.10 | 5.34 |
| Jev 1.16 | 573 | 89.53 | — | 84.58 | 92.50 | 85.43 | 2.74 |

Each arm returned a valid choice for every item. Uniform guessing averages 41.67% and the hindsight majority position per block gives 47.03%. Confidence uses separate temperature fits on the calibration split and normalized Choice probabilities for Jev. ECE10 uses ten bins.

| New block, correct out of 80 | Nova-16 | Combined | Gold | Jev |
|---|---:|---:|---:|---:|
| Irony | 47 | 45 | 52 | 71 |
| WinoGrande | 47 | 49 | 49 | 74 |
| Word sense | 42 | 44 | 54 | 58 |
| COPA | 75 | 75 | 73 | 80 |
| PIQA | 67 | 67 | 64 | 76 |
| HellaSwag | 54 | 53 | 54 | 70 |
| Social IQa | 56 | 57 | 57 | 70 |
| OpenBookQA | 64 | 63 | 64 | 74 |

The protection penalty reduced lost decisions from 38 to 8 when added to gold training, while reducing fixes from 53 to 12. The teacher got 10,919 of 16,384 training decisions right. Its size alone did not guarantee useful supervision. Distillation lowered accuracy relative to gold by 1.72 points (−4.22 to +0.78). The experiment cannot distinguish teacher mistakes from loss weighting as the cause.

Gold performed best in this sample. Its overall gain of 2.34 points (−0.47 to +5.16) came from the three targeted tasks, +7.92 points on 240 examples (+1.25 to +14.58). On 400 others the change was −1.00 (−3.25 to +1.25). The older panel improved by 0.90 points (−0.31 to +2.11). Treat these as exploratory results from one seed with no adjustment for multiple comparisons. The historical panel includes examples from some newly trained families. It measures retention on distinct prompts, not wholly unseen domains.

All five Ray variants got both wordings right on 318/320 pairs, both changed contexts right on 278/280 required changes and all four answers right on 158/160 scenarios. The synthetic set has little power to separate these models. Jev was unmeasured on those scenarios.

## Timing, memory and artifacts

One NVIDIA H100 80GB HBM3. Five warmups per batch size, 64 individual calls and 16 batches of eight. Each call starts after preparing GPU inputs and ends with the selected index on CPU. The first 32 blocks of the mixed panel supplied timing inputs. Median / p95 in milliseconds, with peak allocated tensor memory in GiB.

| Model | Parameters | Single | Eight together | Peak GiB single / eight |
|---|---:|---:|---:|---:|
| Nova-16 | 4,022,468,096 | 35.74 / 46.16 | 45.83 / 54.26 | 7.63 / 7.74 |
| Combined | 4,023,130,374 | 29.83 / 30.32 | 32.99 / 47.08 | 7.63 / 7.74 |
| Jev API | unknown | 196.36 / 276.55 | unmeasured | unknown |

Fixed execution order and one run prevent a speedup claim. The other heads were scored from cached features without independent latency measurement. Jev timing includes network overhead across 640 requests with four workers and no controlled warmup. The [TypeSafe rate](https://typesafe.ai/pricing) implies about $0.0096 for 227,587 input tokens.

Qwen3-8B had 8,190,735,360 frozen parameters and took 38.78 seconds for teacher predictions. Extracting student features took 189.04 seconds. Each head had 662,278 trainable parameters and took 0.83–1.03 seconds to fit. Peak GPU allocations were 17.71 GiB for teacher and 9.86 GiB for student. The [job](https://modal.com/apps/ihky1/main/ap-3mHHMNUulrO8YA4qQJ9Les) measured 379.93 seconds including downloads and evaluation. Modal reported $0.573 of job usage and $0 billed. The client timed out waiting for final log lines, then downloaded every artifact successfully. Checksums and nine tests passed. A test tolerance accounts for FP32 projection rounding between batch shapes. No predictions were changed.

[Metrics and intervals](../checkpoints/ray-v16.1/metrics.json) · [Timing](../checkpoints/ray-v16.1/training.json) · [Predictions](../checkpoints/ray-v16.1/predictions.json) · [Weights](../checkpoints/ray-v16.1/)

**Next test.** Retain Nova-16 as the control. Compare gold training with a margin-triggered penalty that activates only when a previously correct choice risks losing first place. Verify the effect on new families and multiple seeds before promotion.

## Reproduction

Use the [data builder](../experiments/ray161_data.py) with the original local Nova-15 token archive and evaluation files from versions 14.2, 14.3, 15 and 15.3. Download the four additional Parquet files named in the manifest at their pinned Hugging Face revisions under `runs/ray161/{copa,irony,word,wino}.parquet`. Store the corresponding manifest entries without sha256 as sibling JSON files. Research use only. Several upstream licenses are unspecified or dataset-specific. No raw texts or service credentials are included in the artifacts.

Run `python -m experiments.ray161_data` followed by `python -m experiments.ray161_audit`. The [prompt audit](../checkpoints/ray-v16.1/audit.json) covers exact ordered token sequences. The public sets also exclude normalized matching contexts. Near duplicates and upstream pretraining exposure remain possible. The fresh sample is restricted to short inputs. Irony and word sense are balanced by gold class. The other six blocks use random source order.

The [Modal launcher](../experiments/modal_ray161.py) requires a verified free budget, a fresh volume on reproduction and the zero-spend flag. The [training code](../experiments/ray_v161.py) checks checkpoint and input hashes. Copy the verified outputs into a separate reproduction workspace and run `python -m experiments.ray161_eval`. The [offline scorer](../experiments/ray161_eval.py) reuses the saved Jev probabilities. The [live client](../experiments/ray161_jev.py) is only needed for a newly authorized comparison.

The [research loader](../experiments/ray161_predict.py) requires the pinned Qwen3-4B directory, Nova-16 adapter and one head. CPU float32 can differ near ties. The CLI and Inspector defaults are unchanged.

```python
from experiments.ray161_predict import load

choose = load("/path/to/Qwen3-4B", device="cuda")
answer, probabilities = choose("The map got wet in the rain.",
                               "What most likely happened next?",
                               ["The ink ran.", "The ink dried instantly."])
```
