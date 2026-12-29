# Ray Core-11 · Knowledge Transfer

Pre-training plan. Primary endpoint is complete four-way accuracy on
unseen domains and question templates. Also report archived 48 Jev pairs,
five-panel macro versus 10.4 control, retention, calibration and latency.
Seed 17. Compare last two layers versus all E5 blocks and embeddings
under matched schedules. Evaluate direct and recurrent readouts in each.
One H100, 800 s, no retries, estimated ceiling $1.30 including transfer
against conservative $1.41 available on the last confirmed zero cap.
Use the Core-10.4 control parent with no state projection or Prism
training or calls. Earlier shared features have historical exposure.

Replay from Core-10.3, additional SNLI train indices [210000,308304)
after filtering invalid labels ([source and license](RAY_V8.md)),
and 8192 [Core-10](RAY_V10.md) Qwen3-8B soft targets on SNLI and BoolQ
train. No fresh teacher generation. No Yesman or Jev training data.
The test spec uses unfamiliar resource, duration, distance and sorting
problems, flipping both fact and question. Test text stays local.

## Research decisions

- [Qwen3 Embedding](https://arxiv.org/abs/2506.05176) motivates teacher
  distillation for discriminative scoring. Use 55% gold and 45% teacher
  probability on the cached subset. Each step samples 16 soft-target and
  80 additional natural-language rows. No teacher at inference.
- [Making Language Models Robust Against Negation](https://arxiv.org/abs/2502.07717)
  motivates explicit polarity supervision. Here each context has two
  opposite questions, each question has two opposing facts. The loss
  compares all four edges. Sample 16 squares per step from 16384 draws.
- [SimANS](https://aclanthology.org/2022.emnlp-industry.56/) highlights
  negative selection. Our simpler in-batch miner adds weight to the
  highest loss negative eighth on natural and contrast batches. It can
  amplify label noise. This experiment does not isolate its effect.
- [Tiny Recursive Model](https://arxiv.org/abs/2510.04871),
  [Solve the Loop](https://arxiv.org/abs/2605.12466) and
  [What Limits Recursive Reasoning Models](https://arxiv.org/abs/2609.39967)
  motivated a cheap shared-weight refinement experiment. These are
  inspirations, not reproductions. One E5 pass produces 256 features.
  A 96-unit GRU reads those features three times and predicts a correction
  to the original binary logit after each step. Supervise depths 0–3
  with weights 0.5, 0.1, 0.1, 0.3. Depth comparisons isolate inference
  within a jointly trained model. Ranking, actions, rules and advice keep
  their own heads. No generator, parser or external tools at inference.

Train 1536 AdamW steps per arm with identical sampling, 48 rules and
up to 128 replay rows per step. E5 dropout off and gradients enabled,
peak LR 9e-6 for E5 and 2.2e-4 for the heads. Keep the advice classifier
fixed. Store FP32 layers and sharded FP16 differences for the large
token table. Local measurements use the reconstructed checkpoint.

## Reproduction

Run experiments.ray11_data using the original training files, then
experiments.modal_ray11 once under the free credit policy. Copy its outputs
to checkpoints/ray-v11. Run experiments.ray11_eval locally. Only the optional
Yesman agreement uses private files. The teacher cache, base E5 and prior
deltas must match the pinned parent lineage. To use the full model call
`from experiments.ray_v11 import restore` then `net = restore("full")`.
Set `net.depth = 0` for direct scoring. Use `restore("partial")`
for the smaller update. No change to CLI defaults.

## Execution

Both models share 118,498,819 parameters including a 102,561-parameter
refiner. With a single H100 80 GB and seed 17, partial updated 4,128,511
parameters in 60.76 s at 2.80 GB peak PyTorch allocation. Full updated
118,085,503 in 121.42 s at 9.18 GB. “Full” covers all E5 transformer
layers and the input embeddings. The unused pooler stays frozen.
See [manifest](../checkpoints/ray-v11/training.json) and
[artifact checksums](../checkpoints/ray-v11/checksums.json).

The first run trained both arms but its shard writer used ordinal
numbers where the receiver expected starting offsets. The client
stopped at the second shard. No results use that incomplete output.
One separately authorized run used corrected offsets, a tested roundtrip,
a 610 s timeout and temporary Volume storage. Local copies verified
against the remote SHA256 manifest before temporary storage cleanup.
Metered costs were $0.3331 and $0.2891, billed cost $0.00.
Both runs share the same seed. Only the second counts as a measurement.

## Primary transfer test

[Scores](../checkpoints/ray-v11/holdout.json) ·
[Calibration and paired effects](../checkpoints/ray-v11/analysis.json).
Run experiments.ray11_analysis and experiments.ray11_report after evaluation.
Open runs/ray11/transfer.html to inspect the four probabilities by computation
depth. Data are original synthetic examples under the repository terms.
Eight new templates cover four task types across English, Ukrainian,
Spanish and French. The scenario types and wording change together.
The numerical comparison operation is familiar. This does not isolate
operation transfer, language, length or paraphrase robustness. The
Ukrainian templates use fixed noun forms across numbers. Training draws
include repeated flag examples. Counts refer to draws, not distinct texts.

| 640 decisions, 160 squares | 10.4 control | Partial | Full |
|---|---:|---:|---:|
| Single accuracy | 51.41% | 52.66% | 47.50% |
| Correct on both opposing questions /320 | 50 | 79 | 50 |
| Correct on both opposing facts /320 | 24 | 35 | 31 |
| Entire square /160 | 0 | 5 | 0 |
| Same answer on all four | 59.38% | 43.75% | 40.63% |
| Mean confidence | 82.05% | 76.34% | 79.21% |
| 10-bin ECE | .306 | .237 | .317 |
| Brier | .375 | .326 | .373 |

Uniform independent guesses expect 50% single and 6.25% complete,
or ten squares. The constant baseline gives 50% single and zero complete.
Partial minus parent is +3.13 pp on complete squares, 95% resampled
interval [+0.63,+6.88] over eight templates with 5000 draws. Three successes
come from Ukrainian duration, one from Ukrainian resources and one
from English distance. Few templates and one seed limit inference.

In one Ukrainian case a play starts in 12 minutes and the trip takes 19.
Partial assigns 95.3% to arriving early and 97.9% to arriving late.
It changes its decision on 44.06% of required question flips but only
16.56% of required fact flips. This suggests testing explicit comparison
of extracted values and a mutually exclusive answer objective.

## Archived Jev contrast panel

Use the [same public inputs and API snapshots](RAY_V103.md) at a
strictly greater than 0.5 yes threshold. No new API calls. Only this
panel supports the Jev comparison. Its 12 base cases are known from
earlier development. [Scores](../checkpoints/ray-v11/jev.json).

| Model | Correct /96 | Both /48 | Brier |
|---|---:|---:|---:|
| Jev 1.14 | 94 | 46 | .017 |
| Jev 1.16 | 93 | 45 | .020 |
| Core-10.4 control | 50 | 4 | .413 |
| Partial direct | 43 | 2 | .396 |
| Partial refined | 47 | 6 | .405 |
| Full direct | 41 | 3 | .438 |
| Full refined | 44 | 6 | .441 |

Pair improvement versus parent is +4.17 pp for Partial with 95% interval
[−14.58,+22.92] over 12 translated groups. Partial solves 2/16 pairs
without digits in the contexts, versus 16/16 for Jev 1.14. Numerical
comparison alone cannot explain this gap. On the primary test the direct
partial readout solves four squares and depth two or three solves five.
Full solves none at any measured depth. More refinement is not a reliable
fix. There is no matched arm without Qwen or mining, so none of these
results establishes a standalone benefit for either intervention.

## Evaluation protocol

The five-panel index averages RTE entailment accuracy (277), COPA
choice accuracy (100), BoolQ accuracy (3270), SciFact nDCG@10 (300)
and Alchemy action accuracy (899, 23563 candidates). Candidate order and
hashes follow Core-10.4. The direct/recursive evaluations use the same
E5 features. Only binary scores can change with refinement. Effects
use 5000 paired draws within panels, conditional on one seed.
Private Yesman scores count matching decision bands, not label accuracy.
No Yesman content is included. Historical Nano-only suites, hosted
throughput, new Jev API results and Inspector latency are unmeasured.

Training uses the Core-10.4 control delta over the 10.3, 10.2 and
intfloat/multilingual-e5-small (614241f622f53c4eeff9890bdc4f31cfecc418b3)
lineage. Teacher cache revision b968826d9c46dd6066d109eabc6255188de91218.
See [Core-10](RAY_V10.md) and [Core-10.3](RAY_V103.md) for inherited
data rights and provenance. The E5 model is MIT, Qwen3-8B Apache 2.0
and SNLI CC BY-SA 4.0. No new base model redistribution.

## Results and release decision

[Partial](../checkpoints/ray-v11/partial.json) · [Full](../checkpoints/ray-v11/full.json) · [Paired effects](../checkpoints/ray-v11/effects.json)

| Metric | 10.4 control | Partial | Full |
|---|---:|---:|---:|
| RTE | 51.26 | 49.10 | 50.18 |
| COPA | 50.00 | 52.00 | 57.00 |
| BoolQ | 65.35 | 60.64 | 63.91 |
| SciFact nDCG@10 | 55.99 | 57.26 | 59.22 |
| Alchemy | 43.83 | 44.16 | 47.27 |
| Macro | 53.29 | 52.63 | 55.52 |
| Rule paired macro | 20.83 | 26.16 | 31.48 |
| BoolQ Brier | .2217 | .2441 | .2330 |
| Yesman agreement /158 | 73 | 70 | 72 |

Partial minus parent −0.65 pp [−2.67,+1.41]. Full minus parent
+2.23 [+0.19,+4.36]. Full minus partial +2.89 [+0.99,+4.88].
Alchemy unhandled 0. BM25 at 66.17 still leads SciFact.
[Direct full](../checkpoints/ray-v11/full-direct.json) reaches 55.85
macro and 67.28 BoolQ. [Direct partial](../checkpoints/ray-v11/partial-direct.json)
reaches 53.65 and 64.74. Refinement costs 0.33 and 1.02 macro points
respectively. Both intervals include zero. Keep Full direct as a candidate
for further experiments, with no release promotion given transfer failures.

Local arm64 CPU, one thread including tokenization. RTE single pair
20 warm-ups, 256 calls, p50/p95 milliseconds. Partial 12.36/21.12
(direct 12.72/20.97), matched parent 13.71/22.61. Full 12.47/20.29
(direct 12.53/19.71), matched parent 13.24/22.32. No speed claim.
Run experiments.ray11_speed with parent, partial or full. Fresh process
load excludes imports. Eight-pair batches use four warm-ups, 32 calls.
Parent 174.64/288.15 ms, Partial 179.86/232.50, Full 141.27/164.33.
Load times 1.77, 1.62, 6.58 seconds, process peak RSS 539, 739, 718 MB.
These batch timings overlap other local evaluation and are exploratory.
