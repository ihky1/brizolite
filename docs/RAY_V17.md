# brizolite Ray Nova-17 · Decision Architecture

## Protocol before training

Primary endpoint is the accuracy of the distilled two-read student versus Nova-16.2 Nimble on the identical 600 S1MB Choice decisions. Compare published KnowLine Gen5.5 and Jev 1.13 task aggregates separately from a local BF16 KnowLine control. Secondary endpoints on 200 Noul and 200 Score cases are Brier and normalized expected score MAE. Retention uses the same 640 fresh cases from Nova-16.2. Report paired 95% resampling intervals within tasks, conditional on one seed. Never use benchmark labels in the GPU job.

1. Switch to [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B), frozen BF16 text path. Start from the original weights with no Nova-16 adapters. This change also changes rendering and cannot isolate backbone size.
2. Follow [KnowLine's inference notes](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5/blob/main/INFERENCE.md) for a letter readout after Answer, like the short text path. Use identical input tokens for student and teacher. The local renderer flattens JSON and supports one decision at a time.
3. Compare one read and two reads with shared weights. Repeat the text and all criteria before the answer up to 3,000 initial tokens. Time each mode from prepared input through selection.
4. Fit a shared 256-unit projection and three residual outputs on 6,144 training examples. Use 1,536 each from SciQ, QQP, CoLA and STS-B train splits plus 128 reserved calibration examples each. Round STS-B to six levels. Use cross-entropy, plus Brier for Noul and absolute normalized mean error for Score. Calibrate separate temperatures per type and read count. Seed 17, four epochs on both views, AdamW 0.0004, batch 256.
5. Compare gold supervision with 35% soft supervision from frozen [KnowLine Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5) on training rows only. Temperature two, factor four. No Jev requests or Jev supervision.
6. Extend the test-only S1MB panel with HANS, Logical Entailment, Patent Similarity and Generalization Diverse Score. Ten complete tasks, no claim of an official rank. No pooling of unlike metrics.

One Modal H100 job on ihky1, 760 s, no retries. Reserve $1.216 at $0.0016/s from the confirmed $2 floor less $0.11652, $0.45460 and $0.10270 since confirmation. Zero spend cap. [Checkpoints](../checkpoints/ray-v17/models.json) · [Data hashes](../checkpoints/ray-v17/data.json) · [Prior training sources](../checkpoints/ray-v16.2/external.json).

## Results

Nova-17 answered 388 of 600 Choice questions correctly, up from 338. It fixed 109 decisions and lost 59. The gain was **8.33 percentage points** (95% interval +4.33 to +12.50). On the earlier 640 cases, it gained 9.06 points (+6.09 to +12.19), reaching 535 correct. All local inputs were handled. Intervals use 5,000 paired bootstrap draws stratified by task. They exclude training variation across seeds.

| Model | Choice ↑ | Noul Brier ↓ | Score MAE ↓ | Retention ↑ | Choice ECE ↓ |
|---|---:|---:|---:|---:|---:|
| Nova-16.2 Nimble, archived | 56.33% | — | — | 74.53% | — |
| Qwen3.5 once | 61.00% | .20531 | .14655 | 80.94% | .16352 |
| Gold once | 59.83% | .20822 | .14743 | 81.56% | .16746 |
| Distilled once | 60.50% | .20564 | .15155 | 80.47% | .17813 |
| Qwen3.5 twice | 64.33% | .18368 | .10216 | 82.97% | .14322 |
| Gold twice | 63.67% | .18866 | .10460 | 82.34% | .14907 |
| **Nova-17 distilled twice** | **64.67%** | .19416 | .10157 | **83.59%** | .15273 |
| KnowLine Gen5.5 local | 91.67% | .13854 | .08104 | 87.81% | .03065 |
| KnowLine Gen5.5 public | 91.50% | .13784 | .08207 | — | — |
| Jev 1.13 public | 74.83% | .13172 | .07629 | — | — |

Each task contributes 100 cases. Uniform choice averages 38.89%, the majority position baseline reaches 43%. Dashes mark unavailable measurements. The two Qwen controls include temperature calibration. Public scores use the same tasks but different serving setups. The Jev gap fell from 18.50 to 10.17 points. No paired interval is claimed for published aggregates.

| Choice task | Nova-16.2 | Nova-17 | KnowLine local | Jev public |
|---|---:|---:|---:|---:|
| ARCT | 62 | 77 | 90 | 95 |
| BoardGameQA | 41 | 49 | 92 | 61 |
| Corr2Cause | 31 | 38 | 86 | 40 |
| LoNLI | 73 | 79 | 93 | 91 |
| MIQA | 89 | 94 | 95 | 94 |
| Temporal NLI | 42 | 51 | 94 | 68 |

### What changed the decisions?

- Reading twice with the same distilled head added 4.17 points (+1.17 to +7.33) and reduced Score MAE by .04998. The base model also gained 3.33 points from repetition. The remaining cross-version difference combines changes to the backbone, prompt and training.
- Distillation added 1.00 point over Gold twice (−0.67 to +2.67). Against Qwen twice it gained just two correct answers, +0.33 points (−1.17 to +1.83). Noul Brier rose .01047 and calibration worsened. These data give little evidence for deploying the extra head. KnowLine matched 4,971 of 6,144 training labels.
- The local teacher leads by 27 points at the same loaded backbone size. Its exposure to related datasets limits interpretation. Keep the two-read control and test low-rank updates inside Qwen on independent rule, temporal and causal data. Compare against a second teacher such as PPLX Flash 1.3 on unseen task families before attributing gains to reasoning.

### Compute

One [H100 80 GB run](https://modal.com/apps/ihky1/main/ap-muA0UGvGbosOqn67NqpiUS) took 346.74 s including downloads and used [$0.66244 of credits](../checkpoints/ray-v17/usage.json), with $0 billed. Each loaded backbone has 4,539,265,536 parameters. Each student adds 668,446 trainable parameters for 4,539,933,982 total. Feature extraction took 102.42 s for KnowLine, 55.72 s for Qwen once and 101.66 s twice. Training from cached features took 0.61 s for Gold and 0.43 s for distillation. Peak allocated memory reached 14.13 GiB for teacher and 14.17 GiB for student.

| Prepared IDs through selection | p50 ms | p95 ms | Peak GiB |
|---|---:|---:|---:|
| Distilled once | 62.79 | 77.23 | 8.85 |
| Distilled twice | 61.14 | 89.74 | 8.99 |
| KnowLine local | 71.45 | 106.70 | 8.91 |

Four warmups and 40 matched single requests per mode, fixed order, no tokenization or network. The small median difference cannot establish a speed advantage. Two reads nearly doubled batch feature time. No matched timings for Nova-16.2 or Jev.

## Provenance and reproduction

[Small model guide](SMALL_MODELS.md) · [Measured and reference scores](../checkpoints/ray-v17/metrics.json) · [Timing and calibration](../checkpoints/ray-v17/training.json) · [Outputs](../checkpoints/ray-v17/predictions.json) · [Head weights](../checkpoints/ray-v17/).

Use the [English S1MB release](https://huggingface.co/datasets/hotchpotch/S1MB-english-v1/tree/10bcb8c6916b98b966cc1f03aab1781a7c354b4c) and [public results](https://huggingface.co/datasets/hotchpotch/s1mb-result/tree/f30d776d891811c555a5546fb96acc3d791a7826). The [six prior Choice sets](RAY_V162.md) retain their order and answer IDs. New sources are [HANS](https://huggingface.co/datasets/tasksource/hans) (MIT), [Logical Entailment](https://huggingface.co/datasets/tasksource/logical-entailment) (Apache 2.0), [patent phrase similarity](https://huggingface.co/datasets/tasksource/patent-phrase-similarity) (CC BY 4.0) and S1MB Diverse Score (synthetic, no separate license declaration). Score levels preserve normalized value order and Noul uses yes then no. No raw cases redistributed. Mixed licenses and possible pretraining overlap limit claims about deployment or unseen data.

The [text layout](../experiments/ray17_format.py) uses the KnowLine question instruction, answer delimiter and repeated-read pattern from [PelaAI's MIT serving code](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5/tree/890ecc3765a16c8e22b884807e19827fa695eb9a), adapted to a single typed decision in brizolite. The weights are Apache 2.0. See the [MIT notice](#serving-code-notice). The upstream implementation credits [FlexDM](https://github.com/1000luca/FlexDM) and [RE2](https://arxiv.org/abs/2309.06275). Our local reference is BF16 in Transformers. It is not a reproduction of their published server configuration. The public KnowLine run declares related training families for BoardGameQA, Corr2Cause, Temporal NLI and Patent Similarity. The comparison to Jev uses published aggregates only. These ten tasks are a subset of the full leaderboard.

Rebuild in an isolated copy with the original Nova-16.2 external.json and viewer-summary cache. Run `python -m experiments.ray17_sources` and `python -m experiments.ray17_data`. The [launcher](../experiments/modal_ray17.py) requires a verified credit-only budget, zero-cap flag and fresh volume for a new run. Copy verified artifacts to the versioned directory before `python -m experiments.ray17_eval`. The [training code](../experiments/ray_v17.py) uses the same backbone for both new heads. Teacher scores for evaluation are recorded independently. No gradients flow to either backbone. The pack checks that no exact token sequence occurs across training, calibration and evaluation.

For research inference use Transformers 5.17 with the pinned Qwen3.5-4B files. The [loader](../experiments/ray17_predict.py) requires no teacher. The local CPU float32 path may differ near ties. Noul options are ordered affirmative then negative. Score descriptions must run from low to high at equal intervals and the returned score is normalized to [0, 1]. Choice returns a zero-based index. The CLI and Inspector defaults are unchanged.

```python
from experiments.ray17_predict import load

decide = load("/path/to/Qwen3.5-4B", device="cuda", mode="distilled", twice=True)
decide("choice", "My card was declined.", "Where should this go?", ["Payments", "Shipping"])
decide("noul", "Replace it, please.", "Is a refund requested?", ["Refund requested", "No refund request"])
decide("score", "It arrived late but works.", "Rate sentiment", ["Negative", "Mixed", "Positive"])
```

## Serving code notice

KnowLine Gen5.5 serving code by PelaAI, adapted upstream from llm2jev 0.6.1.

MIT License

Copyright (c) 2026 AnyJev contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
