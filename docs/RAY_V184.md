# Ray Pulsar-18.4 · Robust Semantic Execution

## Protocol before training

Primary endpoint is exact final state after four steps on 3 × 80 paired scenarios. Both variants must be correct. Hold out wording, names and compositions. Evaluate a separate unseen primitive outside the six-operation vocabulary and report unsupported behavior. Replay the 720 six-step, 480 payment and 720 lexical requests from [18.3](RAY_V183.md). Count abstentions as failures. Compare Qwen, KnowLine, Ettin and both cascades with the corresponding frozen 18.3 heads and original confidence router, under identical typed decoding. Include strict controls. Use seeds 17, 29 and 43 and 5,000 paired bootstrap draws over story groups within families, averaging seeds first. Router selection sees only calibration examples.

1. Train against illegal intent mass and use the existing typed constraints at inference.
2. Interleave old stories, voice pairs and new balanced scenarios.
3. Supervise transitions at each intermediate state using a simulator during training and frozen Prism Nano-0.11 at inference.
4. Fit per-expert routers to estimate advantage over Ettin on separate synthetic calibration lines. Track both line share and request share.
5. Introduce distractors, indirect descriptions and local pronouns.
6. Test new conditional syntax, indirect transfers and rotations composed from swaps. Report the difference between decomposed and raw unsupported commands.

One H100 job on ihky1, 1,700 s maximum, no configured retries. Reserve $3 from $30 confirmed credits less $6.78 conservatively accounted, zero spend cap. No Jev requests.

Fix the ridge router threshold at +0.05 predicted line correctness advantage. Use 3,072 calibration rows with separate names. Each seed starts from its matching 18.3 head. The training mixture has 40,960 rows, four shuffled epochs, batch 256, AdamW at 0.00035. Sum the original objective and half the per-transition loss on 16,384 action rows. [Data hashes](../checkpoints/ray-v18.4/data.json) · [Frozen model revisions](../checkpoints/ray-v18.4/models.json).

## What is learned

The [generator](../experiments/ray184_data.py) produces 4,096 new four-step stories, 1,024 six-step replay stories and 2,048 quartets. The 29,327 distinct input lines before evaluation include router calibration. The [training code](../experiments/ray_v184.py) penalizes illegal intent probability and rewards all candidate actions that reach the correct next state from the gold previous state. Candidate construction uses names mentioned and the written amount. This is teacher forcing at each step. No gradient passes through Prism. At evaluation, a rejected line invalidates the trajectory and the next step otherwise receives the predicted state.

Each 19-coefficient ridge router uses only Ettin outputs. It estimates the difference between large and small model correctness for intent and applicable pointers. This proxy omits quantity tags and downstream state errors. The actual [cascade](../experiments/ray184_predict.py) sends selected lines to one expert. The [evaluation](../experiments/ray184_eval.py) simulates this using cached scores, and also runs the old 90% gate on the new heads. Use `load('.ettin', expert=('know', knowline_path))` or `expert=('base', qwen_path)` with plain choice strings. CLI and Inspector remain unchanged.

The new panel is synthetic, with one unfamiliar template per primitive, local pronouns and irrelevant bystanders. Four-step variants reverse participant roles. Of the 240 pairs, 194 change final state. In 46 conditional pairs the simulator reaches the same final state. The separate 160 raw cycle commands require three values to change in one step. The current action vocabulary can update at most two. Correct answers about one object can therefore mask an incorrect world. Compare the same cycles after two explicit swaps in the rotation family. These results do not measure unrestricted language transfer.

Rebuild routes with `python -m experiments.ray184_data` using the pinned local tokenizers and 18.3 prerequisites. Run `python -m experiments.ray184_eval` on [archived scores](../checkpoints/ray-v18.4/), then `python -m experiments.ray184_cpu` for local verification. The [launcher](../experiments/modal_ray184.py) uses a separate verified download directory. The [tests](../tests/test_ray184.py) check labels, execution, gradients, routing and weights.

## Results and decision

Keep 18.4 experimental. Standalone Qwen gives the strongest paired result on the new scenarios. Retain the fixed confidence gate as the hybrid reference. The learned gate escalates almost every request and loses six-step accuracy.

| Model | Both states / 240 pairs, 18.3 → 18.4 | Difference in points [95% CI] | Six-step answers / 720, 18.3 → 18.4 | Lexical groups / 180, 18.3 → 18.4 | Payment groups / 120, 18.3 → 18.4 |
|---|---:|---:|---:|---:|---:|
| Ettin | 56.81 → 55.69 | −1.11 [−4.03, 1.81] | 69.12 → 57.22 | 85.37 → 100 | 49.17 → 100 |
| Qwen | 33.19 → 66.39 | +33.19 [32.22, 34.17] | 75.42 → 77.96 | 98.15 → 100 | 93.89 → 99.44 |
| KnowLine | 28.33 → 54.58 | +26.25 [24.44, 28.06] | 67.92 → 74.91 | 78.70 → 99.44 | 26.67 → 94.44 |
| Ettin + Qwen | 34.58 → 65.56 | +30.97 [29.58, 32.36] | 77.36 → 71.99 | 99.07 → 100 | 90.56 → 99.44 |
| Ettin + KnowLine | 30.14 → 56.11 | +25.97 [24.03, 27.92] | 76.48 → 73.33 | 87.59 → 99.44 | 26.67 → 94.72 |

Percentages use three matched seeds. The older heads were rerun with the 18.3 optional typed decoder. Lexical and payment groups require four exact states. Intervals describe sampled groups conditional on templates and seeds. Qwen's primary score ranges from 66.25 to 66.67%, Ettin's from 34.58 to 80.42%. The fixed-to-learned router change is included in the hybrid comparison. The four training changes were bundled. No attribution to an individual loss is possible.

| 18.4 | Binding | Exact final | All steps | Changed steps | Both on 194 distinct pairs | Indirect pairs | Conditional pairs | Rotation pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ettin | 89.38 | 60.76 | 60.76 | 69.86 | 65.46 | 52.08 | 15.00 | 100 |
| Qwen | 83.32 | 66.53 | 66.53 | 71.88 | 82.13 | 99.58 | 0 | 99.58 |
| KnowLine | 79.83 | 57.22 | 57.22 | 63.07 | 67.53 | 63.75 | 0 | 100 |
| Ettin + Qwen | 85.36 | 67.08 | 67.08 | 74.34 | 81.10 | 96.67 | 0 | 100 |
| Ettin + KnowLine | 82.08 | 59.58 | 59.58 | 67.00 | 69.24 | 67.50 | 0.83 | 100 |

No 18.4 model abstained on the new 480 scenarios. Copying the initial state scored 0%. All executed Prism paths matched deterministic simulation on the same predicted actions. Gold-action performance was not separately measured. The [conditional diagnostic](../checkpoints/ray-v18.4/conditional.json) isolates a systematic reversal. For “Unless B has at least as much as A, one goes to B from A”, Qwen recognized the conditional operation 960 times out of 960 across seeds but reversed the two roles every time. KnowLine got four directions right. This is a failure on one new construction. Next test paraphrases varying predicate polarity and argument order independently.

In 160 raw three-way rotations, every system scored 0% exact state. After decomposing the same cycles into two swaps, standalone Qwen scored 99.79%. This is a structural limit of the single-action interface. The next executor needs to generate multiple primitive actions for a single instruction.

### Router ablation on identical 18.4 weights

| Cascade | Gate | New pairs | Six-step answers | New lines escalated | New requests escalated |
|---|---|---:|---:|---:|---:|
| Ettin + Qwen | Fixed | 63.33 | 79.54 | 32.60 | 79.51 |
| Ettin + Qwen | Learned | 65.56 | 71.99 | 67.40 | 100 |
| Ettin + KnowLine | Fixed | 59.31 | 80.83 | 32.60 | 79.51 |
| Ettin + KnowLine | Learned | 56.11 | 73.33 | 55.23 | 99.65 |

The learned gate costs 7.55 and 7.50 points respectively on six-step answers. The proxy rewards local pointer correctness even when it does not improve the final decision. Test trajectory-level utility with an explicit compute penalty next. No measured hybrid speedup, answer calibration, general-language retention or S1MB score is available.

### Compute and verification

One H100 80 GB job used $0.4114 of credits, $0 billed, 297 seconds including idle time. Final log streaming timed out. Artifacts passed checksum checks and the detached container was stopped. Timings use seed 17, four warm-ups and 40 six-action requests, prepared tokens to host logits excluding decoding and Prism. Training time includes router fitting where applicable and sums three heads per encoder.

| Encoder | Parameters including Prism | Trainable head | Training s | Parser p50 / p95 ms |
|---|---:|---:|---:|---:|
| Ettin | 17,006,960 | 111,376 | 13.07 | 5.05 / 5.14 |
| Qwen | 4,540,692,080 | 410,896 | 12.72 | 51.28 / 52.15 |
| KnowLine | 4,540,692,080 | 410,896 | 12.72 | 50.75 / 50.85 |

Each learned cascade has 4,557,600,915 parameters including one Prism and 19 router coefficients. An initial CPU check exposed a wrong local checkpoint path. After correcting it all 2,560 Ettin answers and abstentions agreed with H100 replay. One arm64 thread took 7.31 / 7.90 ms including tokenization and execution when applicable.

[Metrics](../checkpoints/ray-v18.4/metrics.json) · [Unconstrained controls](../checkpoints/ray-v18.4/strict.json) · [CPU](../checkpoints/ray-v18.4/cpu.json) · [Usage](../checkpoints/ray-v18.4/usage.json) · [Checksums](../checkpoints/ray-v18.4/checksums.json)
