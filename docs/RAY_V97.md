# Ray v9.7 · Scaling & Distillation

## Locked design

Four arms: 17M and 68M, each with and without Qwen. No inherited Ray
weights. Same upper four layers and final norm unfrozen, width-128 heads,
v9.6 binding and hybrid path, optimizer, 250 contrastive steps and 2,500
joint steps at batch 128. Equal training examples and order for seeds
17/29/43, not equal FLOPs. Identical initialization within size and seed.
Use the [v9.6 corpus and provenance](RAY_V96.md), 80,000 rows, SHA256
e90bff42ea4807ddfcfa44f84b5888deb42df6c8d1292c1d4e3ef4eb8924bb02.
Primary: macro paired exact over all nine v9.4–6 synthetic transfer
families. Paired bootstrap over unordered operand groups within family,
5,000 draws conditional on templates and seeds. Secondary: prior retention,
human Tangrams, new unseen phrasing, coverage, bit Brier and latency.
These are known development panels and do not establish open-domain
transfer. Use [Ettin 17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m/tree/987607455c61e7a5bbc85f7758e0512ea6d0ae4c)
and [68M](https://huggingface.co/jhu-clsp/ettin-encoder-68m/tree/ac19ae4bc51093b31c475665ac872a936d056cc2).
One bounded H100 job up to 1,500 s, no automatic retries, conditional on
a verified zero spend cap and remaining credits.

[Qwen3 4B Instruct 2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554)
scores 4,096 unique synthetic training strings sampled equally from old
and new rows. Four binary questions, both A/B orders. Keep the four
averaged A/B probabilities only if every bit matches the known mask
and the largest order gap is at most 0.15. Shared cache for both sizes.
Add 0.25 times direct-head BCE on accepted rows per batch. No hidden
states, generated text, human examples, or test queries sent to Qwen.
The control sees the same rows and gold labels. Teacher accuracy on
this sample is a filter diagnostic, not a held-out benchmark.

## Prism diagnostic

Compare [Prism v0.7](PRISM_V07.md) JEPA and CE using the same frozen
Ettin binder on 512 four-object scenes, three two-step alternatives per
scene. Held-out command templates and names. Measure raw and gold-action
rollout separately. Simulator decides the unique correct alternative for
a target object and a rank rule. First predicted match wins, otherwise
first alternative. Compare copy, gold state, reference rules and Ray.
The comparison covers these two frozen heads, not JEPA training in general.

## Results

[Training](../checkpoints/ray-v9.7/training.json) · [Teacher](../checkpoints/ray-v9.7/teacher.json) · [Scores and intervals](../checkpoints/ray-v9.7/summary.json) · [Planning](../checkpoints/ray-v9.7/prism.json)

Percentages averaged over three seeds. Primary has 368 prompts per seed.
Paired requires both masks correct. Human and legacy also use paired scores.
Coverage measures the selective path. Brier is for the direct head.

| Ray | Paired | Exact | Coverage | Brier ↓ | Legacy | Human | Medals paired | Implicit exact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|17M|10.34|24.11|34.51|.348|76.98|77.91|0|49.11|
|17M + Qwen|7.87|25.58|31.43|.354|81.94|79.40|5.56|47.56|
|68M|22.99|36.69|28.62|.343|70.54|87.99|48.61|59.56|
|68M + Qwen|24.46|38.66|26.81|.330|72.22|80.76|45.83|58.67|

Scaling gains 12.65 pp [10.03, 15.35] without KD and 16.59 pp
[14.12, 19.14] with KD. Conditional 95% intervals for KD are
−2.47 pp [−4.63, −0.31] at 17M and +1.47 pp [−0.46, 3.47] at 68M.
These intervals omit training variance beyond the three seeds.
Qwen got 213/4096 masks right, 231 passed order stability, only seven
passed both (17 training rows). The study tests sparse extra supervision.
A gold-only reweighting control and a higher-yield teacher are needed
before crediting soft labels. Teacher load took 49.65 s and scoring 57.50 s.

| Ray | Total / trainable | Mean H100 training s | Local p50 / p95 ms |
|---|---:|---:|---:|
|17M|16,835,359 / 2,268,447|36.68|3.77 / 6.26|
|17M + Qwen|same|37.52|3.79 / 4.74|
|68M|68,215,839 / 8,988,703|54.05|33.40 / 41.53|
|68M + Qwen|same|54.16|32.48 / 37.64|

Training loop only. Ray inference on arm64 CPU, one thread, seed 17,
20 warm-ups then 256 single requests. Prism latency unmeasured.

### Choosing a plan

27,576 unique-winner decisions from 473 eligible scenes, reusing 48 medal
prompts. Decisions within scenes are correlated. First choice scores 32.75%.

| Rule source | Simulator or gold actions % | Raw Prism CE % | Raw Prism JEPA % |
|---|---:|---:|---:|
|Reference|100|74.01|74.01|
|17M|59.08|48.20|48.20|
|17M + Qwen|58.88|47.93|47.93|
|68M|65.37|52.25|52.25|
|68M + Qwen|61.70|49.73|49.73|

Both heads predict identical ranks (paired scene bootstrap difference
[0, 0] pp). Binding scores 72.40% with 8/3072 unhandled commands.
Both score 60.81% final vs copy 11.39%, 60.68% all steps, 60.18%
on 1,361 changed plans and 37.75% on 498 causal pairs. Gold actions
bring both to 100%. Prioritize command binding and rule interpretation.
Use 68M without KD for the next planning study. Retain the fast 17M control.

Recompute locally with the pinned encoders in .ettin and runs/ettin68,
the prior checkpoints and SCONE files from v9.6. Run
`python -m experiments.ray97_eval` then `python -m experiments.ray97_prism`.
