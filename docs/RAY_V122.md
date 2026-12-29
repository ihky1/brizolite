# brizolite Ray Nova-12.2 · Abstract Generalization

## Preregistered design

One seed (17), one H100 job in ihky1, 3500 seconds maximum, no retries.
Confirmed $0 cap and at least $6 free. Reserve $5.60 including overhead.
Start both arms at [Nova-12.1 LoRA](RAY_V121.md) on the same pinned Qwen3-0.6B.
Primary endpoint is all four correct in 160 new groups (20 in each of
eight settings). Single decisions, fact and question pairs, original
640 development prompts and five inherited panels are secondary. Use
5,000 bootstrap resamples over settings. Jev 1.16 is archived only on
the development prompts. No test labels go to Modal.

One shuffled pass per arm on 1,000,000 rows. 950,848 generator decisions
(seed 122) include 30 question variants per polarity for supply and
single-number interventions. Replay 24,576 original Core-11.1 synthetic
rows with 35% archived Qwen3-4B-Instruct-2507 soft labels, plus 20,480
SNLI and 4,096 BoolQ train rows. See [teacher provenance](RAY_V111.md)
and [data sources](RAY_V121.md). Keep a separate synthetic calibration
split (seed 333), fit scalar temperature by log loss. Test new settings
and wording including parity, exceptions and state changes. They are
synthetic probes, not a random sample of real-world queries.

Prism experiment: predict the other state's normalized final embedding
given the current embedding and signed numerical edit. Use both directions
and a detached target. Compare with copying the original representation.
The auxiliary predictor receives neither question polarity nor a target
label. It is discarded at inference. This adapts the JEPA objective,
without loading Prism's old domain-specific weights. Matched Ray-only
control has the same initialization, batches, ranking and distillation.
No separate attribution for corpus size versus teacher supervision.

## Results

[Scores](../checkpoints/ray-v12.2/summary.json) · [Data hashes](../checkpoints/ray-v12.2/data.json) · [Runtime](../checkpoints/ray-v12.2/training.json) · [CPU audit](../checkpoints/ray-v12.2/audit.json)

| Model | New /640 | Complete /160 | Fact pairs /320 | Opposite pairs /320 | Old /640 | Old complete /160 | Macro ×100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nova-12.1 | 385 | 20 | 75 | 100 | 499 | 67 | 56.47 |
| Nova-12.2 Ray | 375 | 3 | 70 | 106 | 489 | 66 | 55.57 |
| Nova-12.2 Ray + Prism | 390 | 4 | 75 | 122 | 454 | 58 | 56.69 |
| Jev 1.16 | — | — | — | — | 640 | 160 | — |

No missing binary predictions. Prism versus parent on complete groups
was −10.00 pp (95% interval −26.25 to 0), versus Ray alone +0.63 pp
[−1.88, 3.75]. The parent solved 16 Ukrainian frost groups, three
altitude and one relay. Prism solved three frost and one relay. Neither
solved a complete interval, parity, race, switch or exception group.
The apparent gain of five individual answers masks lost consistency.

| Panel ×100 | Parent | Ray | Ray + Prism |
|---|---:|---:|---:|
| RTE | 71.12 | 72.92 | 72.92 |
| COPA | 75 | 68 | 71 |
| BoolQ | 73.98 | 77.06 | 76.51 |
| SciFact nDCG@10 | 54.46 | 55.32 | 57.25 |
| Alchemy | 7.79 | 4.56 | 5.78 |

Prism gains 1.12 macro points [0.28, 2.05] over Ray, only 0.23
[−1.73, 2.14] over parent. Matched item bootstrap cannot quantify
seed variance. Retain Nova-12.1. Of 1M rows, 972,577 distinct prompts
still concentrate 95.08% of rows in four comparison patterns.

## Why the latent prediction can be misleading

On 128 fresh in-domain edits (32 groups, CPU), copying gives MSE 0.50835,
Prism 0.00355 and reversing the edit 0.00371. Every edit in training flips
the correct decision. A predictor can learn to invert a state while largely
ignoring the supplied action. Next mix edits crossing a boundary with
equally large edits staying on the same side, include irrelevant changes
and test multiple possible actions from each initial state.

Synthetic temperature fitting worsened fresh ECE for Ray (26.27% to
31.49%) and Prism (17.33% to 31.73%). An exploratory refit on the old
640 after seeing this failure reduced fresh ECE to 11.92% and 7.87%
respectively (parent 12.83%). Fresh Brier after refit was 0.2669,
0.2522 and 0.2429 for Ray, Prism and parent. Treat as exploratory and
keep raw logits by default. Calibration changes no decisions.

## Resources

H100 80 GB, 8,005 steps each, 1,150.85 s Ray and 1,165.24 s with Prism.
596,049,920 frozen plus 1,278,209 trainable parameters (597,328,129 total).
Prism adds 525,824 training-only parameters (598,853,953 total).
Peak allocated 25.09 GB. Job metered $3.12 covered by credits, billed $0.
Five warmups then 20 batches, p50/p95 milliseconds excluding tokenization.

| Model | Batch 1 | Batch 8 |
|---|---:|---:|
| Parent | 27.84 / 29.21 | 28.08 / 38.52 |
| Ray | 28.30 / 28.60 | 28.41 / 28.67 |
| Ray + Prism | 30.78 / 31.08 | 30.66 / 31.14 |

Both use the same inference graph. CPU decisions reproduced 32/32 Ray
and 31/32 Prism on one fresh group per setting. GPU scores above.
Run experiments.ray122_data locally, experiments.modal_ray122 once with
a verified free budget, verify and copy the returned artifacts into
checkpoints/ray-v12.2, then run experiments.ray122_eval and
experiments.ray122_audit. No changes to CLI defaults.
