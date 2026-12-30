# brizolite Ray Nova-15 · Foundation Decision Training

## Protocol fixed before training

Primary endpoint is macro accuracy on 320 previously unused public decisions, 80 per domain. Compare independent statement verification (primary) with direct letters on the same adapted Qwen3-0.6B, Nova-14.5 balanced with four views, and Jev 1.16. Report the equal mean of temperature-scaled logits as exploratory only. Secondary retention panel uses the previous 1,600 decisions in descending version order. Use paired resampling within tasks. One seed (17), one H100 job on ihky1, 2,400 s timeout, no retries, $3.84 credit reserve ($5 floor with confirmed zero spend cap).

1. Expand to 200,000 decisions. Start from Nova-14.5 balanced, update rank-8 Q/V adapters on the first 16,384, fold them into the frozen backbone, then fit two residual heads on all decisions for three epochs.
2. Mix gold labels equally with Qwen3-4B-Instruct-2507 probabilities averaged over two option orders for those 16,384 decisions. Use hard labels elsewhere.
3. Mix natural inference, reading, intent, emotion and reasoning examples from [sources](RAY_TRAIN.json) and [tasks](RAY_TASKS.json). See [generator](../experiments/ray15_pack.py) and [counts and hashes](../checkpoints/ray-v15/data.json).
4. Shuffle options and apply capped inverse square-root class weighting to five recurring classification sources.
5. Fit one categorical temperature per route on 4,096 reserved cases grouped by normalized context or question. Exclude exact test keys. This split applies to this round only. Parent and upstream pretraining exposure could remain.
6. Evaluate new review, climate disclosure, contract and social situations. [Panel revisions and licenses](../checkpoints/ray-v15/external.json). Contract options include three random distractors. Research use only.

Direct uses a single A–F prompt. Verification sees one answer at a time in a completed statement and learns both binary validity and relative rank with equal loss weights. The two paths share LoRA training. Their difference includes input format, objective, output head and compute. No test labels go to Modal. No teacher at inference.

## Reproduction and interpretation

Use the [Nova base setup](RAY_V12.md), the pinned train caches and all five preceding external panels. Put the parquet files from the recorded source revisions under `runs/ray15/{yelp,climate,ledgar,social}.parquet`. Match their SHA-256 values before proceeding. Use the existing Jev predictions for scoring. Regenerating them with `experiments.ray15_jev` separately requires API access and a budget.

```sh
python -m experiments.ray15_data
python -m experiments.ray15_pack
python -m experiments.ray15_parent
# Only after checking workspace, free credits and zero cap. One run per volume.
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray15
cp runs/ray15/verified/* checkpoints/ray-v15/
python -m experiments.ray15_eval
python -m experiments.ray15_pairs
```

For local research inference use [Decision](../experiments/ray15_predict.py). A positive margin indicates a preference for Yes over No. Only the relative distribution across choices has temperature calibration. Independent scores can accept several statements or none. The final choice always takes the best available answer.

```python
from experiments.ray15_predict import Decision
ray = Decision()
context = "Ben handed the only key to Amy."
claim = "{answer} now has the key."
margin = ray.verify(context, claim, "Amy")
probabilities = ray.choose(context, claim, ["Amy", "Ben"])
```

[Earlier Nova-14](../experiments/ray14_data.py) already asked about each option separately. Here the model evaluates a supplied statement template or a generic question–answer claim, using its own Yes/No projection plus a learned correction. The natural training corpus generally uses the generic form. We did not rewrite 200,000 examples into fluent assertions. A separate [exploratory CPU probe](../experiments/ray15_pairs.py) tests explicit substitution on four hand-written relations with ten name pairs each. Swapping the two names reverses the gold answer without moving the options. Score both members correct. This probe was designed after launch and before scoring. It is separate from the primary panel.

## Results

| Route | Reviews /80 | Climate /80 | Contracts /80 | Social /80 | New /320 | Prior /1600 | New Brier ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nova-14.5 | 73 | 45 | 72 | 42 | 232 | 996 | .411 |
| Nova-15 verification | 72 | 42 | 75 | 43 | 232 | 963 | .404 |
| Nova-15 direct | 74 | 47 | 73 | 50 | 244 | 991 | .379 |
| Direct before residual head | 77 | 46 | 74 | 48 | 245 | 1001 | .388 |
| Verification before residual head | 74 | 41 | 75 | 46 | 236 | 943 | .410 |
| Equal mix | 74 | 42 | 74 | 49 | 239 | 998 | .381 |
| Jev 1.16 Choice | 80 | 52 | 79 | 68 | 279 | 1371 | .201 |

Each task contributes 80 cases. Retention weights each of 20 task blocks equally, including three sets of the same four tasks. Random guessing averages 39.58% on both panels. The post-hoc majority letter per task gets 48.44% and 44.75%. No invalid outputs. [Full metrics](../checkpoints/ray-v15/summary.json) include paired wins, task counts, NLL (probability floor 1e-15), 10-bin ECE and multiclass Brier. Jev probabilities are normalized, and its reported choice determines correctness.

The primary verifier tied Nova-14.5 (18 gains and 18 losses, paired 95% interval −3.75 to +3.44 pp). At a zero margin it accepted multiple options on 61/320 and none on 45/320. Plausibility does not establish a unique winner. Direct gained 3.75 pp (17 gains and 5 losses, +0.94 to +6.56 pp), with eight of the twelve net gains on social reasoning. Direct versus verification remains uncertain (−0.31 to +7.81 pp). Direct trails Jev by 10.94 pp and changed by −0.31 pp on retention versus Nova-14.5 (−2.44 to +1.88). Intervals use 5,000 paired resamples within fixed tasks, conditional on one seed.

The shared adapter with the original letter projection already recovered the direct gains. The extra residual head reduced accuracy slightly while improving Brier. There is no independent control for the teacher, weighting or data scale. SNLI contributes 89,572 of 200,000 decisions. Training has two to five options, while 80 prior cases have six. The sixth direct residual has no positive supervision. Temperature scaling changed direct Brier from .380 to .379 and verification from .402 to .404 on the fresh panel. Keep the existing CLI default.

## Compute

[Training log](../checkpoints/ray-v15/training.json) · [Teacher](../checkpoints/ray-v15/teacher.json) · [Predictions](../checkpoints/ray-v15/predictions.json)

One H100 80 GB, BF16 backbone, 596,049,920 parameters plus 1,146,880 trainable adapter parameters folded for inference. The direct and verification heads add 134,022 and 133,377 parameters respectively. The teacher got 12,563/16,384 training decisions correct. Total timed work 702.93 s including teacher, adapter 162.78 s, feature extraction 113.56 and 331.59 s, heads 1.70 and 1.91 s. Peak allocated across stages 39.16 GB.

On two-option reviews, p50/p95 were 35.67/41.83 ms direct and 33.02/38.32 ms verification with both answers batched. Five warm-ups then 20 single requests per route, synchronized GPU, excluding tokenization. Too few observations to infer an overall speed advantage. Jev network p50/p95 were 210/369 ms across 320 requests with four workers, 126,616 input tokens. Different hardware and network overhead prevent a speed comparison. Cold start, eight-request latency, RSS and matched parent timing unmeasured.

[Modal run](https://modal.com/apps/ihky1/main/ap-yJszvcWFtszVwL4iaGtEek) metered $0.96140017 in credits, billed $0.00.

## Explicit substitution probe

[Local CPU results](../checkpoints/ray-v15/pairs.json) use FP32 and four threads. Direct got 56/80, generic verification 35/80 and explicit filled claims 64/80. Both counterfactuals were correct for 26, 12 and 30 of 40 pairs respectively. Filled claims solved all pairs on key transfer, invitation negation and transport assignment. All three methods scored 0/10 complete pairs on finish order. For example, “Ben finished after Amy” requires picking Amy as first. This exposes sensitivity to relation direction. Templates supply human interpretation of the question. Ten name swaps per template do not establish generalization across wording. Next test automatic claim construction against human templates and generic verification on held-out paraphrases and reversed relations.
