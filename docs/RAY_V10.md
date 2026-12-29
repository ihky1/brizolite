# brizolite Ray Core-10 · Universal Decision Architecture

## Locked experiment

One matched seed (17) starting from Core-9.8 base delta core-17 on the
same pinned Ettin 68M. One H100 job, 2200 s timeout without retries.
Workspace zero spend cap and ≥$4 credits confirmed. Primary endpoint
is unweighted macro of RTE accuracy, COPA choice accuracy, BoolQ validation
accuracy, SciFact test nDCG@10 on fixed BM25 top ten and SCONE Alchemy
test first-action selection. Use the same candidate pools and task-specific
native encoding. Core-9.8 uses its binary mean-logit probe. Report paired
bootstrap conditional on examples, retention on the 368 transfer prompts,
Brier and latency. These are development benchmarks. Compare complete
systems, with additional training and changed input serialization.

Use the [v8.3](RAY_V83.md) first 1.28M and [v8.2](RAY_V82.md)
extra slices for 200k negation, 200k tables, 200k updates and 120k
actions. No MS MARCO. Input SHA256
5ee269843e2dba444e9b0706934b5c2edcebdddad1d8c42f27877234994e88b9.
One epoch, grouped 256, 7814 steps. Replay 48 rules and 32 Prism
transitions on alternate steps. Score 8192 SNLI/BoolQ training rows
with Qwen3-8B and mix 30% Yes/No probability into their labels.
Predict frozen Prism v0.7 JEPA per-object latent vectors from text and
score both cosine similarity and exact state on held-out names and wording.

## Interface

The shared Ettin encoder consumes question then context (37 and 72 tokens
respectively). A pooled 256-dimensional projection feeds classification,
ranking, action scoring and a four-object projection into the frozen Prism
v0.7 JEPA space. The v9 rule decoder still uses its own eleven slots over
the same encoder. The caller chooses the task. Free-text options are scored
individually and batched. Long options can be truncated and ties favor the
first. Ranking and action logits are relative, not confidence estimates.

Use the pinned [Ettin 68M](RAY_V97.md) snapshot in runs/ettin68 with
the trainable [delta](../checkpoints/ray-v10/core-17.safetensors).

```sh
python -m experiments.ray10_demo 'The museum is closed.' 'Is the museum open?'
python -m experiments.ray10_demo 'The door opened.' 'cause:' 'Someone turned the key.' 'The door was painted.'
python -m experiments.ray10_demo --task ranking '' 'Which bird cannot fly?' 'Penguins cannot fly.' 'Owls fly quietly.'
python -m experiments.ray10_demo --task rule '' 'Finish first or third.'
```

For reproduction run experiments.ray10_data against local v8.2, v8.3
and v9.7 archives. Check credits and zero spend cap before using the
single-job experiments.modal_ray10 runner. The [teacher](../checkpoints/ray-v10/teacher.json)
uses [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B/tree/b968826d9c46dd6066d109eabc6255188de91218)
with thinking disabled and Yes/No logit normalization. Inputs are
decoded training tokens, including truncation. No test prompts or
generated explanations. Only the SNLI and BoolQ slices receive soft
targets. Keep source corpora private and follow the linked source terms.
Copy the three files from runs/ray10-model to checkpoints/ray-v10.
Run experiments.ray10_eval twice with arguments core98 and core10.

## Run record

[Training manifest](../checkpoints/ray-v10/training.json). Modal supplied
an NVIDIA H200 for the H100 request. Student loop 379.28 s, teacher
download and scoring 217.65 s. Student peak allocated 4.19 GB. Total
68,744,226 parameters, 9,517,090 trainable. Qwen agreed with 7167 of 8192
training labels. Labels were blended even on disagreements. The 2M schedule
counts rows, including repeated examples. It excludes 187,536 rule and
125,024 alignment draws with replacement. This study has no separate
ablation of the new heads, data, distillation or alignment.

Run experiments.ray10_plans for the secondary two-step test. The latent
projection is trained against gold-action JEPA targets, then operates
on raw text and structured initial balances. It feeds back its own
predictions at the second step. In the separate modular comparison the
v0.7 binder and world models stay frozen and only Ray's rule changes.

[Planning diagnostics](../checkpoints/ray-v10/plans.json). On 512 scenes
and 1536 two-step plans, raw command binding is 72.40% with 8/3072
unhandled. Both frozen dynamics heads reach 100% given gold actions.

| Forecast | Final | Both steps | Changed (1361) | Causal pairs (498) |
|---|---:|---:|---:|---:|
| Copy |11.39|10.35|0|0|
| Prism CE or JEPA |60.81|60.68|60.18|37.75|
| Core-10 aligned |9.11|8.01|1.54|0|

Across 27,576 correlated choices, 9.8 and 10 select the right plan
54.88% and 53.97% with original Prism. With simulator states they
reach 69.23% and 68.11%. With Core-10 latent forecasts they reach
34.50% and 34.05%. Keep the original modular pipeline. Prism latency
and standalone binder retraining are outside this run.

## Matched evaluation

[9.8](../checkpoints/ray-v10/core98.json) · [10](../checkpoints/ray-v10/core10.json)
· [Paired differences](../checkpoints/ray-v10/effect.json). Scores scaled
to 100. Last column uses 5000 paired resamples within tasks, conditional
on one seed. The macro mixes nDCG and accuracy, so it is a benchmark index.

| Panel | n | Core-9.8 | Core-10 | Difference [95% CI] |
|---|---:|---:|---:|---:|
| RTE |277|57.40|56.68|−0.72 [−8.66, 6.86]|
| COPA |100|50.00|60.00|+10.00 [−3.00, 22.00]|
| BoolQ |3270|62.78|64.07|+1.28 [−0.49, 3.03]|
| SciFact nDCG@10 |300|38.41|54.42|+16.01 [12.57, 19.39]|
| Alchemy first action |899|2.22|36.60|+34.37 [31.14, 37.71]|
| Macro |5 tasks|42.16|54.35|+12.19 [8.95, 15.22]|

BM25 alone scores 66.17. Neither reranker beats it. Alchemy includes
23,563 legal candidates, zero unhandled scenes and 4.06% random accuracy.
SCONE training actions target this task directly. Without Alchemy the
mean gain is 6.14 points. BoolQ Brier improved from .230 to .221.
On nine families of prior rules, paired exact increased 11.81 → 14.12,
individual exact 35.30 → 40.16, bit Brier .323 → .277. Only seed 17
is comparable here. The original 9.8 three-seed figure is different.

arm64 CPU, one thread, one binary text pair per call, 20 warm-ups, 256
measurements including tokenization. p50/p95 in ms were 30.49/40.94
and 43.95/50.53 respectively. Separate runs and different padding
(9.8 up to 96, 10 fixed 112) limit architectural timing claims.

On 1024 single transitions the latent cosine was .649. Exact state
31.05% lagged copying (34.67%). Only 3.29% of 669 changed states were
correct. Gold-action Prism reached 100%. The direct projection needs
better object binding before it can replace an explicit simulator.
