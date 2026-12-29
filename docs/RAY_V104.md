# Ray Core-10.4 · Semantic Contrast and Prism Nano-0.11

Locked design. Primary outcome is both answers correct on the existing
48 contrasts (12 linked groups, 4 languages). Secondary outcomes include
the Core-10 five-panel macro, rule retention, calibration and plan choice.
Reuse archived Jev predictions. Test prompts are known, never training inputs.
Seed 17, one bounded H100 job (850 s, no retry), estimated ceiling $1.40
against at least $1.67 remaining under the confirmed zero cap.
Use Core-10.3 replay with identical digest, licenses and splits, plus
synthetic contrast groups generated with seed 104 and training-only
Prism names and commands. Compare matched continuations from Core-10.3
with simulator CE alone versus CE plus cosine alignment to tuned Prism.
Both inherit prior Prism exposure. This isolates incremental alignment only.
Prism continues v0.7 JEPA dynamics with the original frozen text binder.

## Reproduction

Use the [Core-10.3 replay](RAY_V103.md) archive as runs/ray104/data.zip.
Run experiments.modal_ray104 once under the free credit policy. Copy
jepa.safetensors into checkpoints/prism-v0.11, and both Ray deltas
and training.json into checkpoints/ray-v10.4. Run experiments.ray104_eval
and experiments.ray104_probe locally. The private Yesman panel is optional.
Only aggregate retention counts leave the local run directory.

The generator creates 4096 groups of four translations and two outcomes.
The margin term favors a higher positive logit, BCE sets the decision
threshold and a variance penalty encourages agreement across translations.
The sampled frames cover eligibility, limits, purchases, queues and cards.
Numeric positives always use a higher number, so testing reversed question
polarity matters. The exploratory probe changes the question while holding
the facts fixed, using the same score template with unseen three-digit values.
It is a diagnostic on one template, not an independent transfer benchmark.

Each arm sees 1600 batches of up to 256 replay rows, 64 contrast rows,
80 rules and 64 state examples. The last two E5 layers update at a peak
learning rate of 8e-6 and the shared adapter and task heads at 1.8e-4.
The judgment classifier stays frozen. Load either arm with
`experiments.ray_v104.model("prism")` or `model("control")` over the
Core-10.3 dependency chain. Inference uses only one E5.

Prism uses 32768 synthetic one-step transitions and 128 updates to the
v0.7 dynamics MLP. Its eight state vectors remain fixed. Its text binder
is reused for evaluation only. The control also uses the frozen state
vectors for classification. Neither arm uses test outputs as targets.

## Contrast and transfer

[Saved outputs](../checkpoints/ray-v10.4/jev.json). The 96 decisions are
correlated translations. The paired interval resamples 12 families, not 96 rows.

| Model | Correct /96 | Both /48 | Positive scored higher /48 |
|---|---:|---:|---:|
| Core-10.3 | 50 | 2 | 15 |
| 10.4 simulator | 50 | 4 | 18 |
| 10.4 + Prism | 50 | 4 | 18 |
| Jev 1.14 | 94 | 46 | 48 |
| Jev 1.16 | 93 | 45 | 48 |

[Fit check](../checkpoints/ray-v10.4/fit.json). On 347 further draws
excluding complete training groups, the same templates yield 90.13%
pair success for the simulator and 90.06% with Prism, up from 4.03%.
Partial example overlap is possible. On [reversed questions](../checkpoints/ray-v10.4/probe.json)
the parent gets both answers right for 32/160 contexts, simulator 17
and Prism 13. All fail every four-answer group. The intervention changes
both number range and phrasing. Do not assign the whole gap to polarity.
Next, balance both question directions for each fact and hold numbers
constant across paraphrases before testing new numeric ranges.

## Prism Nano-0.11

[Weights and metadata](../checkpoints/prism-v0.11/) ·
[Control](../checkpoints/ray-v10.4/control-plans.json) ·
[Alignment](../checkpoints/ray-v10.4/prism-plans.json).

The 98144-parameter dynamics component changed (weight L2 distance 0.159).
Its isolated duration was overwritten by Ray timing in the original manifest.
The logging key has been corrected. No paid rerun. The 17M command encoder
and binding component stay frozen. On 512 scenes, 1536 two-step plans,
binding is 72.40% with 8/3072 commands unhandled. As in 0.7, gold actions
yield 100% final states. Raw commands give 60.81% final, 60.68% both steps,
60.18% changed, 37.75% causal pairs. Frozen CE matches tuned JEPA.
Copy yields 11.39% final. The simulator ceiling leaves no visible gain
for tuning the transition network here.

| Plan selection (27576 correlated choices) | Core-10.3 | Simulator | + Prism |
|---|---:|---:|---:|
| Raw external Prism | 34.47 | 32.97 | 31.69 |
| Oracle states | 39.54 | 37.20 | 35.20 |
| Internal state projection | 32.97 | 31.87 | 32.35 |
| Copy | 32.75 | 32.75 | 32.75 |

Selection uses decoded rule masks and deterministic first-match tie breaking.
It measures different skills from text action scoring. A perfect transition
model alone cannot repair rule errors. Keep Prism as a separate simulator
diagnostic. Do not require its alignment loss for general Ray training.

[Paired effects](../checkpoints/ray-v10.4/paired-effects.json) from
experiments.ray104_effects use 5000 draws conditional on this seed and
fixed questions. Relative to the parent, +4.17 points in contrast pairs
has a 95% interval of −6.25 to +18.75. Relative to simulator supervision,
alignment loses 1.27 points in plan selection [−1.40, −1.15] resampling
512 scenes. These intervals omit training variance and new rule wording.
Contrast Brier worsens from 0.317 to 0.413 (control) and 0.407 (Prism).

## Matched panels

[Simulator](../checkpoints/ray-v10.4/control.json) · [Prism](../checkpoints/ray-v10.4/prism.json) · [Differences](../checkpoints/ray-v10.4/effects.json)

| Outcome | 10.3 | Simulator | Prism |
|---|---:|---:|---:|
| RTE 277 | 51.62 | 51.26 | 51.26 |
| COPA 100 | 53 | 50 | 49 |
| BoolQ 3270 | 65.81 | 65.35 | 64.95 |
| SciFact nDCG@10 300 | 55.88 | 55.99 | 56.29 |
| Alchemy 899 | 37.37 | 43.83 | 44.05 |
| Macro | 52.74 | 53.29 | 53.11 |
| Rule paired macro | 18.06 | 20.83 | 20.83 |
| BoolQ Brier | .2159 | .2217 | .2212 |
| Single transition exact 1024 | 5.76 | 8.59 | 12.79 |
| Changed exact 669 | 1.05 | 1.79 | 1.35 |
| Yesman agreement /158 | 74 | 73 | 73 |

Copy scores 34.67 on single transitions. Yesman measures agreement only.
Macro delta versus 10.3 is +0.55 [−1.25, +2.34] for simulator supervision
and +0.37 [−1.36, +2.09] with Prism. Incremental Prism effect −0.18
[−1.08, +0.73] points. Paired 95% bootstrap, 5000 draws per panel.

H100 80 GB, 118659426 total and 4289118 trainable Ray parameters.
Simulator and Prism arms took 68.00 and 67.92 s respectively, peak PyTorch
allocation 2.87 GB each. Local arm64 CPU single thread binary pair including
tokenization, 20 warm-up, 256 timed, p50/p95 milliseconds. Simulator
11.96/20.39 vs parent 10.63/17.64. Prism 12.72/21.47 vs parent 10.63/17.76.
