# Ray Core-11.1 · Relational Reasoning

Pre-training protocol. One matched seed 17. Full Direct from Core-11
is frozen. The primary metric is all four correct on the existing 160
fact × question groups. This is now a development set with known domains.
Use the same 640 independent prompts for Jev 1.16 and all arms. Secondary
endpoints are five-panel transfer, retention, calibration and latency.
No test prompt, Jev label or Yesman row enters training.

One H100, 400 s maximum without retries. The last confirmed $3 minus
subsequent usage leaves about $0.71 on the confirmed zero cap.
Use a conservative $0.64 envelope. Synthetic training generator seed 111,
6144 draws with repeats. Add 8192 training examples from the prior
SNLI/BoolQ Qwen3-8B cache. Attempt 24576 fresh Qwen3-4B-Instruct-2507
probabilities on synthetic rows, recording coverage. Compare complete
head with each component removed separately and a plain MLP control.
No Prism call. No automatic CLI or Inspector promotion.

## Design and controls

- Two ordered context slots use the first sentence and the remaining
  text when at least two period tokens are present, otherwise token
  halves. Each slot is paired with the question by a shared MLP.
  This is weak binding. There is no explicit entity linker.
- On exactly two matched unsigned integers, a learned comparator
  receives scaled values and a bounded signed difference. A learned
  direction vector conditions its contribution on the question.
  The parser does not resolve units, times or coreference. Its features
  encode an ordering prior. Neither E5 nor the MLP learns subtraction
  from raw text here.
- Question-conditioned attention reads context tokens among the first
  48 positions of the joint sequence. Global pooling still sees up to 128.
- A consistency loss pushes both opposing question probabilities and
  opposing fact probabilities to sum to one during training. It cannot
  enforce correctness or resolve ambiguous input at inference.
- The teacher sees each unique training pair once. It scores Yes vs No
  using just the next token, with no free-form rationale. Mix 35% fresh
  teacher probability into synthetic labels. Use 45% archived probability
  in the [Core-11 natural-language subset](RAY_V11.md). The latter
  inherits SNLI and BoolQ licensing, hashes and train-only partitions.
  The local synthetic generator is original. Teacher revision
  [Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554).
- Same seed, initialization, shuffled draws and optimizer in seven runs.
  Complete removes nothing. Five controls remove one component apiece.
  Plain disables slots, comparator, attention and consistency but keeps
  distillation. Disabled branches are masked, still allocated, and get
  no useful gradient. All models include a quarter of the frozen binary
  logit. No training updates to other routes or to Core-11 itself.

## Evaluation protocol

The [test generator](../experiments/ray11_holdout.py) has eight templates
with 20 variations each and four decisions per variation. It covers four
languages with unequal representation. Questions are disjoint from new
training questions, but related patterns and domains informed the design.
No independent claim of unseen operation transfer. Scores use a fixed
strictly greater than 0.5 threshold. The paired intervals resample eight
templates 5000 times, conditional on one seed. Template-level results with
all zeros or ones cannot capture uncertainty on new families. Random
independent guesses expect 10/160 complete squares. Always yes gets 0/160
and 320/640. No model gets access to the other three rows at inference.

Jev uses 640 separate [System One requests](../experiments/ray111_jev.py)
with one noul question each. Each response was matched against its
original prompt before scoring. No private inputs, no interactive outputs.
Remote time includes network overhead, so there is no speed ratio.
Only the 640 decisions are shared with Jev.

The five-panel index reuses the [Core-11](RAY_V11.md) scorer and data.
Binary RTE, COPA and BoolQ are rerun for every arm. Ranking, Alchemy,
structured rules and advice heads and their inputs are identical by
construction. Reuse the parent scores for those routes. The direct
control must reproduce every parent decision. Transfer intervals on
the five panels resample matched rows, 5000 draws per panel.

## Reproduction

Run experiments.modal_ray111 under the credit policy with the Core-11
parent shards and runs/ray11/natural.zip. The launcher checks downloaded
SHA256 digests. Place verified files in checkpoints/ray-v11.1. The
raw Jev cache lives in runs/ray111/jev.jsonl. Recreating it with
experiments.ray111_jev requires a separate API budget. To score locally
run experiments.ray111_eval. For individual binary logits use
`score(restore('full'),load_head(),[(document,question)])` from
experiments.ray_v111. Keep both modules in evaluation mode on CPU.

## Results

[640 decisions](../checkpoints/ray-v11.1/transfer.json) · [Five panels](../checkpoints/ray-v11.1/panels.json) · [Training](../checkpoints/ray-v11.1/training.json) · [Teacher audit](../checkpoints/ray-v11.1/teacher-audit.json)

| Arm | Accuracy % | Complete /160 | Both facts /320 | Both questions /320 | Macro |
|---|---:|---:|---:|---:|---:|
| Jev 1.16 | 100 | 160 | 320 | 320 | unmeasured |
| Core-11 refined | 47.50 | 0 | 31 | 50 | 55.52 archived |
| Core-11 direct | 48.75 | 0 | 34 | 50 | 55.85 |
| Complete | 47.50 | 11 | 102 | 51 | 55.66 |
| No binding | 50.78 | 10 | 126 | 42 | 54.48 |
| No comparator | 50.47 | 2 | 37 | 63 | 55.78 |
| No question attention | 50.94 | 14 | 121 | 59 | 56.49 |
| No consistency | 50.63 | 6 | 102 | 54 | 55.92 |
| No additional teacher | 59.53 | 25 | 166 | 80 | 55.06 |
| Plain MLP | 50.78 | 1 | 32 | 43 | 57.99 |

Complete gains 6.88 pp in whole groups over direct (95% interval 0 to
16.88) but loses 0.19 macro points [−1.93,+1.55]. No teacher gains
8.75 pp in complete groups over the full head [−1.88,+21.27].
The exploratory winner gets 17 of 25 successes on the Ukrainian
duration template. Plain gains 2.15 macro points [−0.35,+4.62].
The comparison is subject to selection among seven arms. Neither
winner is promoted. The direct/complete/no-teacher/hosted Brier on
the 640 rows is .347/.351/.353/.003. BoolQ Brier worsened from .217
to .239 with the complete head. Inherited SciFact and Alchemy scores
are 59.22 and 47.27, zero unhandled Alchemy cases. Rule paired macro
31.48 and Yesman agreement 72/158 are inherited from Core-11.

Teacher coverage was 20602 distinct pairs for 24576 training rows,
plus 8192 cached natural-language decisions. The new teacher agreed
with 83.58% of synthetic labels, including 100% on badge ownership
but just 47.15% on the English early-arrival template. It uses
next-token scoring only. No-teacher removes both soft targets
together. The inherited parent has historical Qwen exposure.
Removing the comparator loses 9 complete squares versus the complete
head. This result is conditional on the other components. Full-size
scaling and isolated training of a larger encoder were not tested.

## Resources

H100 80 GB, 98.06 s including 75.54 s for fresh teacher preparation
and inference. The student process peaked at 3.65 GB PyTorch allocation,
excluding the separate teacher process. Total parameters 118647428,
148609 in each new head, 900 steps per arm. See manifest for timings.
Modal billed $0 after free credits. Jev used 200224 input tokens,
about $0.0042 at the [introductory rate](https://docs.typesafe.ai/models.md).
The Jev p50/p95 including network was 217.54/302.05 ms. No latency
comparison to a remote service is inferred.

[Local latency](../checkpoints/ray-v11.1/latency.json), arm64 CPU, one
thread, alternating models, tokenization included. RTE single-pair
20 warm-ups, 256 calls, direct p50/p95 11.54/18.40 ms and complete
11.71/18.84 ms. Eight pairs per batch, two warm-ups and 32 calls,
118.38/122.66 and 117.73/131.03 ms. Cold start and RSS unmeasured.
