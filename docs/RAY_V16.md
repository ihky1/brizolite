# brizolite Ray Nova-16 · Scaling Study

## Protocol fixed before training

Measure the change in macro accuracy from increasing Qwen3 size and from adding the same Ray training. Primary endpoint is the average across 32 equal blocks of 80 public decisions from Nova-15.3, 15.2, 15 and 14.5 through 14.1. These are historical panels. Reuse the matching Jev 1.16.0 responses by digest. Report paired 95% resampling intervals, calibration, retention and separate intervention groups from 15.1 and 15.3. No tuning on evaluation labels.

Use unmodified Qwen3 chat weights at 0.6B, 1.7B and 4B with thinking disabled, then the same three with fresh rank-8 Q/V LoRA. Base here means the original chat checkpoint. Include Nova-15 direct as a historical trained control with a different training budget. Same chat template, last-token A–F readout, one forward pass and no decoding. Fit only a temperature on 1,024 calibration examples per arm. This cannot change top choice.

Seed 17, one pass over 8,192 gold examples from the [Nova-15 public mix](RAY_V15.md), grouped by normalized context or question, excluding exact test contexts. AdamW, batch 32 by length and option count, peak LR 3e-5. Fixed input and step budget, compute increases with size. [Pack](../experiments/ray16_pack.py) · [Data hashes](../checkpoints/ray-v16/data.json) · [Qwen3 revisions](../checkpoints/ray-v16/models.json).

One H100, BF16, 850 seconds maximum, no job retries, $1.36 free credit reserve at $0.0016/s, ihky1 zero spend cap. Measure synchronized GPU inference from prepared IDs through selection, 5 warmups then 64 individual requests and 16 batches of eight with identical inputs per arm. Report PyTorch peak allocated bytes, excluding driver and host RAM. Jev timing includes network and service time. Its device and memory are unknown.

## What changed

**Ray 4B scored 74.30% against Jev's 85.43%.** The strongest improvement came from the underlying checkpoint. Unadapted 4B already reached 73.01%. Among matched Ray runs, 4B beat 0.6B by 12.11 percentage points (95% interval 10.08 to 14.10). Against historical Nova-15 direct, the gain was 8.83 points (6.84 to 10.78). That comparison also changes training history.

| Model | Primary % | Macro24 % | Recent 640 % | Older 1,920 % | ECE10 % ↓ |
|---|---:|---:|---:|---:|---:|
| Jev | 85.43 | 86.16 | 83.91 | 85.94 | 6.46 |
| Qwen3 0.6B | 54.80 | 57.14 | 57.66 | 53.85 | 7.43 |
| Ray 0.6B | 62.19 | 66.25 | 66.56 | 60.73 | 7.06 |
| Qwen3 1.7B | 67.46 | 70.92 | 67.66 | 67.40 | 10.06 |
| Ray 1.7B | 63.59 | 67.22 | 63.59 | 63.59 | 7.97 |
| Qwen3 4B | 73.01 | 75.78 | 72.66 | 73.12 | 15.32 |
| Ray 4B | 74.30 | 77.22 | 74.22 | 74.32 | 8.57 |
| Nova-15 direct | 65.47 | 69.17 | 68.91 | 64.32 | 4.84 |

All systems returned valid choices. Uniform guessing averages 38.65%. Always taking the most common correct position within each test block gives 44.22% with hindsight. ECE10 measures the confidence gap in ten bins. The primary metric includes all 2,560 decisions.

| Training effect vs own checkpoint | Difference in points | 95% paired interval |
|---|---:|---:|
| 0.6B | +7.38 | +5.51 to +9.41 |
| 1.7B | −3.87 | −5.27 to −2.54 |
| 4B | +1.29 | +0.43 to +2.15 |

A single training recipe transferred unevenly. On 1.7B it fixed 119 decisions and broke 218. HellaSwag fell from 42.5% to 30.0%. Ray 4B fixed 83 and broke 50. Its gap to Jev was −11.13 points (−12.85 to −9.49), with 118 wins, 403 losses and 2,039 ties. Jev won 29 blocks, tied two and lost one. Irony (55.0% vs 87.5%) and WinoGrande pronoun resolution (64.2% vs 92.5%) were the largest family gaps.

Intervals resample matched cases within each block 5,000 times. The metrics file also resamples whole blocks. Intervals describe this fixed panel and one seed. They exclude training variation and uncertainty about future tasks. Comparisons are exploratory with no multiplicity correction.

## What happens when wording or facts change

| Model | Both wordings correct / 320 | Answer flips / 320 ↓ | Required changes correct / 280 | All four correct / 160 |
|---|---:|---:|---:|---:|
| Qwen3 0.6B | 180 | 67 | 72 | 35 |
| Ray 0.6B | 211 | 54 | 137 | 69 |
| Qwen3 1.7B | 267 | 53 | 241 | 121 |
| Ray 1.7B | 264 | 23 | 192 | 105 |
| Qwen3 4B | 319 | 1 | 279 | 159 |
| Ray 4B | 318 | 2 | 278 | 158 |
| Nova-15 direct | 176 | 108 | 181 | 66 |

These 640 synthetic cases combine two contexts and two wordings per scenario. Forty context pairs keep the same target, so the change column excludes them. Jev was unmeasured here. The original 4B already solved 159 of 160 complete scenarios. The public decisions show substantially more room for improvement. At 1.7B, fewer rephrasing flips came with fewer correct responses to changed facts.

## Cost and speed

NVIDIA H100 80GB HBM3. Times in milliseconds are median / p95 per call. Batch eight measures the entire batch. Memory in GiB is peak live GPU tensor allocation. No tokenization or input transfer is timed. The original models are frozen. Nova-15 was loaded for inference only.

| Model | Inference parameters | One | GiB | Eight | GiB | Trainable / seconds / peak GiB / steps |
|---|---:|---:|---:|---:|---:|---|
| Qwen3 0.6B | 596049920 | 70.37 / 110.91 | 1.147 | 84.89 / 103.90 | 1.189 | — |
| Ray 0.6B | 596049920 | 22.92 / 27.55 | 1.179 | 22.46 / 22.85 | 1.22 | 1146880 / 40.3 / 11.07 / 258 |
| Qwen3 1.7B | 1720574976 | 25.60 / 30.96 | 3.279 | 24.91 / 28.97 | 3.362 | — |
| Ray 1.7B | 1720574976 | 23.11 / 23.96 | 3.279 | 23.18 / 25.65 | 3.362 | 1605632 / 28.8 / 18.61 / 258 |
| Qwen3 4B | 4022468096 | 34.22 / 42.66 | 7.623 | 37.85 / 49.08 | 7.744 | — |
| Ray 4B | 4022468096 | 30.46 / 31.75 | 7.623 | 33.23 / 48.69 | 7.744 | 2949120 / 54.4 / 38.03 / 258 |
| Nova-15 direct | 596183942 | 24.13 / 25.52 | 1.179 | 24.71 / 25.38 | 1.221 | — |

The first 0.6B baseline is an outlier. It ran during background checkpoint downloads and verification. The cause was not isolated. Each arm ran once in fixed order. Merging the adapter leaves the same inference graph, so timing differences within size do not establish an adapter speedup. Training time covers optimizer steps, excluding loading and scoring. Larger models also have more trainable adapter coefficients.

Jev 1.16.0 took 213.41 / 529.21 ms across 2,560 archived network requests with no controlled warm-up. Its server latency, parameter count and memory are unavailable. A direct GPU speed ratio would be misleading. Modal reported $0.291 in job usage covered by credits and $0 billed. No new Jev requests.

**Next test.** Keep original 4B and Ray 4B as separate controls. Test a lower learning rate with a penalty for changing confident correct decisions on replay examples. Use fresh human-written ambiguity and irony cases, randomized model order and several seeds. Keep Nova-15 direct for compact deployment until a smaller challenger improves on it.

## Reproduction and limits

Use the [training sources](RAY_TRAIN.json), [task definitions](RAY_TASKS.json) and local archived inputs from [15.3](RAY_V153.md), [15.2](RAY_V152.md) and [15](RAY_V15.md). Their versioned manifests record revisions, licenses and panel digests. The same 2,560 unique decisions span 24 task labels. WiC, MRPC, WinoGrande and OpenBook each occur in three blocks. Macro24 gives each label equal weight. The 640 most recent decisions are separated from the older 1,920 for retention. Pretraining exposure is unknown. These results cover English multiple choice within 235 input tokens.

The normalized context (or question when context is empty) has 7,484 unique values for training, 983 for calibration and 2,880 for testing, with no cross-split matches. Related wording can remain. The three new adapters start from the pinned Qwen3 chat checkpoints with no inherited adapter, teacher or auxiliary verifier. All use 702,708 unpadded training tokens. All six matched arms use the same calibration split. **Historical control correction** — the new calibration subset was part of Nova-15 training. Ignore its refitted temperature in the raw log and use the original Nova-15 direct temperature from its own calibration split for confidence metrics. Top-1 is unchanged. Jev uses its recorded Choice probabilities normalized over options.

With the previous local archives and the pinned 0.6B weights in `runs/ray12/base`, run `python -m experiments.ray16_pack`. The [launcher](../experiments/modal_ray16.py) requires a verified free budget, a new empty volume for a reproduction and the zero-spend flag. It downloads the two larger checkpoints inside the job and verifies digests. Keep reruns in a separate workspace. Copy only verified outputs to the versioned directory, then run `python -m experiments.ray16_eval`. The [scorer](../experiments/ray16_eval.py) needs no API calls. Archived individual request times stay local. The [training code](../experiments/ray_v16.py) uses a common inference path after folding adapters.

Research-only [artifacts](../checkpoints/ray-v16/) include [metrics](../checkpoints/ray-v16/metrics.json), [timing and memory](../checkpoints/ray-v16/training.json), [Jev timing](../checkpoints/ray-v16/jev_timing.json) and three adapters. See the [local loader](../experiments/ray16_predict.py). No CLI or Inspector default changes. CPU inference uses float32 and may differ near ties.

```python
from experiments.ray16_predict import load

choose = load("1.7B", "/path/to/pinned/Qwen3-1.7B")
answer, probabilities = choose("Send a replacement. Please do not refund me.",
                               "Is a refund requested?", ["Yes", "No"])
```
