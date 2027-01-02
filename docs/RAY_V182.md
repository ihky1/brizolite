# brizolite Ray Pulsar-18.2 · Neural Grounding

## Protocol locked before training

Primary endpoint is exact four-object final state on the same 480 distinct six-action histories from [18.1](RAY_V181.md), excluding repeat questions. Compare Qwen and KnowLine with the corresponding 18.1 Prism tracker, and Ettin on the same cases. Also compare answers on all 720 requests and 240 full triples. The earlier failure informed this design. Treat this panel as a regression test. A new held-out test has 120 groups of four payment commands (two directions × active and passive). The endpoint there is all four final states correct. Use paired 5,000-draw bootstrap intervals by story group with seeds 17, 29 and 43 together.

1. Frozen, causal Qwen3.5 and KnowLine with their respective Pulsar-18 LoRA weights, plus frozen Ettin 17M. Encode each line independently. Gather the final subtoken of each word. Train the same bidirectional GRU architecture over each line.
2. Predict word tags for names and numbers. Pair declared names and digit values in textual order. Only four single-word names and values 0–7 are supported.
3. Store explicit initial and current values keyed by object name, resolving mentions against this memory.
4. Predict operation and source/destination pointers. Use digit spans for amounts. Restrict decoded operation classes by line position, roles by available names. Use learned question intent for lookup, reverse lookup, original owner and sum, then perform the requested readout and match against option text.
5. Roll out the frozen Prism Nano-0.11 JEPA network with hard state updates on predicted inputs. Run a deterministic simulator and initial-copy control on the same inputs offline. Reject unmatched decisions and count them as errors. Outside the structured input contract use archived 18.1 Prism predictions for matched full-system comparisons. Ettin is a standalone specialist on the structured panel.
6. Curriculum horizons 0, 1, 2, 4 and 6. Each stage has 1,024 generated stories, three epochs, 32 stories per batch, AdamW 0.001. Supervision is on each line within each story. The executor receives no gradient. All test labels stay local. Training excludes every test line. Templates cover English and Ukrainian. Held-out names, operations and phrasing are distinct axes. The new panel tests unfamiliar English payment wording for a known transfer operation.

One bounded H100-class Modal job on ihky1, 1,700 s maximum, no configured retries. Reserve $3 from $30 confirmed credits less $1.015, $1.538 and $1.250 in subsequent usage, confirmed zero spend cap. No Jev requests. The [data manifest](../checkpoints/ray-v18.2/data.json) records generator settings and hashes. [Model sources](../checkpoints/ray-v18.2/models.json) · [Generator](../experiments/ray182_data.py) · [Training](../experiments/ray_v182.py) · [Launcher](../experiments/modal_ray182.py).

## Results

Keep this as a specialist. It can recover a six-step history of swaps, but a change in how people describe a transfer still breaks the link between a name and a role. All percentages below average three seeds. Unhandled requests count as wrong. A state can be exact even if the question is misunderstood.

| Model | Exact final / 480 | Answer / 720 | All three answers / 240 | Six-family macro |
|---|---:|---:|---:|---:|
| Qwen 18.1 Prism | 0.00 | 30.65 | 2.08 | 42.75 |
| Qwen 18.2 | 53.33 | 57.87 | 50.83 | 60.90 |
| KnowLine 18.1 Prism | 0.07 | 48.19 | 23.47 | 58.75 |
| KnowLine 18.2 | 52.01 | 60.69 | 54.31 | 67.08 |
| Ettin 17M specialist | 54.79 | 49.26 | 42.36 | — |

The exact-state denominator drops the second wording of each triple for every model, including 18.1. Relative to the matching 18.1 Prism arm, Qwen gains 53.33 percentage points on state [52.08, 54.79] and 27.22 on answers [23.70, 30.79]. KnowLine gains 51.94 [50.97, 52.99] and 12.50 [8.10, 16.90]. Brackets give paired 95% intervals conditional on the three seeds and templates. Ettin leads Qwen by 1.46 points on state [−0.49, 3.33] and trails by 8.61 on answers [−11.25, −6.02].

The six-family macro uses archived 18.1 Prism answers for 120 WinoGrande and 120 WiC items. The router left those and all 2,600 earlier retention items untouched. No new general-language ability or calibration measurement follows from this replay. The structured path emits an index or abstains. The specialist replaces the 18.1 tracker and changes supervision, training lengths, parsing and execution together.

| Strict model | Binding | Whole action | Changed steps | All steps | Both causal finals | Unhandled answers |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 84.85 | 79.73 | 62.25 | 53.26 | 52.50 | 34.86 |
| KnowLine | 87.20 | 77.67 | 61.10 | 51.88 | 50.97 | 30.19 |
| Ettin | 85.41 | 82.66 | 60.49 | 54.65 | 51.81 | 47.18 |

All initial states were correct. Copying them gives 5.625% final accuracy. A rejected action invalidates the trajectory. The quantity diagnostic requires a numeric action with the right magnitude. Each executed Prism path matched the deterministic simulator on the same predicted inputs across both panels. There is no measured benefit from learned execution here. Gold actions were never fed to the specialist. A separate gold-action score was not measured.

| Answer accuracy, 180 per family | Badges | Ukrainian lockers | Sum | Conditional |
|---|---:|---:|---:|---:|
| Qwen | 100.00 | 96.30 | 9.26 | 25.93 |
| KnowLine | 99.44 | 100.00 | 10.93 | 32.41 |
| Ettin | 93.15 | 75.19 | 6.67 | 22.04 |

## New payment wording

| Model | All four states / 120 | Single state / 480 | Active | Passive |
|---|---:|---:|---:|---:|
| Qwen | 41.39 | 77.29 | 78.19 | 76.39 |
| KnowLine | 8.61 | 65.90 | 31.81 | 100.00 |
| Ettin | 8.06 | 29.65 | 27.64 | 31.67 |

No archived 18.1 payment predictions exist. Qwen's single-state score ranges from 54.17% to 91.04% across seeds. KnowLine recognized the operation in every case yet often reversed the participants. Next test paired role reversals and active/passive paraphrases on unseen verbs, then measure sums separately with correct states supplied.

## Exploratory decoding

After inspecting errors, restrict operations by participant count and available quantities, and question types by option vocabulary. On the same 720 items this gives 66.76% Qwen, 64.72% KnowLine and 65.00% Ettin. Retrying abstentions with the matching archived 18.1 Prism model raises the first two to 73.66% and 77.18%. These reuse the development panel. The constraints alone leave payment group accuracy unchanged for both 4B models and move Ettin to 8.33%. Both features are opt-in in the [predictor](../experiments/ray182_predict.py).

## Cost and reproducibility

5,120 generated stories contain 15,166 distinct training lines. Each seed has 480 updates. One H100 80 GB job used $0.298 of credits with $0 billed over 227 seconds including idle time. Times below include the feature cache build and all three seeds per encoder. Prism adds 98,144 frozen parameters. Totals exclude any optional fallback.

| Encoder | Total incl. Prism | Trainable | Elapsed s | Parser p50 / p95 ms |
|---|---:|---:|---:|---:|
| Qwen | 4,540,692,080 | 410,896 | 55.89 | 49.37 / 50.70 |
| KnowLine | 4,540,692,080 | 410,896 | 63.89 | 50.01 / 52.25 |
| Ettin | 17,006,960 | 111,376 | 7.91 | 4.98 / 5.06 |

H100 latency covers prepared IDs to host logits for one story at a time, excluding tokenization, decoding, Prism and fallback. Seed 17, four warm-ups and 40 six-action requests. [Local Ettin](../experiments/ray182_cpu.py) on one arm64 CPU thread took 7.23 / 8.51 ms for the full specialist including tokenization and execution when applicable, with the same sampling scheme. All 1,200 decisions including abstentions matched GPU replay. No matched full-path 4B or 18.1 timings.

[Weights and telemetry](../checkpoints/ray-v18.2/) · [Checksums](../checkpoints/ray-v18.2/checksums.json) · [Metrics and intervals](../checkpoints/ray-v18.2/metrics.json) · [Exploratory results](../checkpoints/ray-v18.2/exploratory.json) · [CPU](../checkpoints/ray-v18.2/cpu.json) · [Usage](../checkpoints/ray-v18.2/usage.json)

With the 18.1 evaluation sources and pinned tokenizers available locally, run `python -m experiments.ray182_data` to rebuild routing, then `python -m experiments.ray182_eval` to score archived logits without cloud compute. See the [scorer](../experiments/ray182_eval.py) and [tests](../tests/test_ray182.py).
