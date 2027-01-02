# Ray Pulsar-18.3 · Semantic Action Understanding

## Protocol before training

Primary endpoint is exact final state for all four versions of a new transfer (two voices × two directions). Use 60 groups each in three synthetic domains with unseen verbs and names. Each request asks for a sum with an unaffected bystander. Compare frozen Pulsar-18 encoders Qwen3.5-4B and KnowLine-4B plus Ettin 17M with the corresponding 18.2 heads on identical features. Report all results, including regressions. Use matched seeds 17, 29, 43 and 5,000 bootstrap resamples of groups within domains, averaging seeds first. Replay 720 six-step questions and 480 payment questions as development panels. Use the same strict decoder and frozen Prism Nano-0.11 throughout. Count abstentions as failures.

1. Add paired active and passive paraphrases.
2. Contrast opposite directions via a source/destination margin and align role scores across voices.
3. Include a separate conditional-action stage with both predicate orders.
4. Teach combined queries through sum intent and two pointers. Arithmetic stays deterministic.
5. Route individual lines to Qwen or KnowLine when Ettin's minimum intent or relevant pointer probability falls below 0.90. No labels or task IDs enter routing. Measure invocation share separately from latency.
6. Score new domains independently of training. No changes to the general Ray fallback.

One H100 job, 1,700 seconds maximum, zero configured retries. Reserve $3 from the last $30 confirmed credits less $6.12 metered, ihky1 spend cap $0. No Jev requests.

## Reproduction and limits

The [generator](../experiments/ray183_data.py) produces 24,802 distinct training lines. Training uses the five original stages, four stages of 1,024 quartets (transfer, conditional, sum, transfer), then repeats four-step stories. Each stage takes 96 AdamW updates at 0.001. The 960 total updates double the 18.2 budget. The [auxiliary objective](../experiments/ray_v183.py) rewards a margin between correct and reversed pointers and similar margins across wordings. The two transfer stages sample different quartets. The gate stage teaches who sends and who receives. Frozen Prism decides if the transfer occurs. Supervision never backpropagates through arithmetic or state execution. Gains cannot be attributed to one component.

All scenarios use a bounded four-object simulator. The new panel covers diverting watts, licensing rights and donating points. It fixes the amount at two, uses non-saturating states and shuffles names and options. Each domain supplies one verb pair in shared syntax. Rights are treated as transferable units by convention. This tests narrow lexical transfer, with neither new operations nor open-ended real-world understanding. The two older panels informed development.

The [predictor](../experiments/ray183_predict.py) takes a choice request with one declaration, one action per line, a question and unprefixed candidate strings. For the cascade, pass `expert=('base', qwen_path)` or `expert=('know', knowline_path)` to `load` with an Ettin path. The default experiment decoder has no answer probability. Its routing threshold uses internal softmax scores, not calibrated answer confidence. Calibration, S1MB, general-language retention and full cascade latency are unmeasured. CLI and Inspector defaults remain unchanged.

With the [pinned models](../checkpoints/ray-v18.3/models.json), 18.2 dependencies and local tokenizers present, rebuild routes with `python -m experiments.ray183_data`, replay [saved scores](../checkpoints/ray-v18.3/) with `python -m experiments.ray183_eval` and check Ettin with `python -m experiments.ray183_cpu`. The [launcher](../experiments/modal_ray183.py) saves remote files to a separate verified directory. Copy verified files into the version directory before replaying a new run. [Data hashes](../checkpoints/ray-v18.3/data.json) · [Scorer](../experiments/ray183_eval.py) · [Tests](../tests/test_ray183.py)

## Findings

Keep this experimental. The new supervision strongly improves recognition of transfers in familiar syntax. Repeated state updates remain unreliable. The best single model for new transfers regressed on six-step answers.

| Encoder | New all-four states 18.2 → 18.3 | Change in points [95% CI] | Payment all-four 18.2 → 18.3 | Six-step answers 18.2 → 18.3 |
|---|---:|---:|---:|---:|
| Ettin | 54.63 → 85.37 | +30.74 [26.85, 34.63] | 8.06 → 49.17 | 49.26 → 45.97 |
| Qwen | 53.15 → 98.15 | +45.00 [41.85, 48.15] | 41.67 → 93.89 | 57.87 → 51.71 |
| KnowLine | 31.67 → 78.70 | +47.04 [43.15, 50.93] | 8.61 → 26.67 | 60.74 → 60.32 |
| Ettin + Qwen | 50.93 → 99.07 | +48.15 [45.19, 51.30] | 34.44 → 90.56 | 58.61 → 50.79 |
| Ettin + KnowLine | 36.11 → 87.59 | +51.48 [47.41, 55.56] | 7.50 → 26.67 | 63.47 → 65.19 |

Percentages average three seeds. New and payment panels have 180 and 120 groups respectively. Each group requires four exact states. Intervals describe sampled groups conditional on these seeds and templates. Ettin ranges from 75 to 100% on the primary endpoint. Qwen ranges from 95.56 to 100%. The 18.2 hybrids are retrospective controls using the same router. Re-encoding in different batches slightly changes some archived 18.2 scores, including KnowLine six-step accuracy (60.69% archived). No historical files were replaced.

On fresh groups the Qwen cascade gains 0.93 points over Qwen alone [0.19, 1.85]. On the 720 six-step questions the KnowLine cascade gains 4.86 points over standalone KnowLine [3.29, 6.57], but only 1.71 over its matched 18.2 cascade [−0.60, 3.98]. Both 18.3 cascades route 43.30% of new lines and 53.65% of six-step lines. At least one line reaches the large model on 89.35% and 97.82% of requests respectively. Replay selects cached logits. Loading both encoders incurs additional memory and a speed improvement has not been demonstrated.

### Six-step diagnostic

| 18.3 | Binding | Exact final | All steps | Changed steps | Both causal finals | Sum answers | Conditional answers | Mean unhandled / 720 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Ettin | 81.93 | 52.50 | 52.50 | 57.01 | 49.58 | 1.85 | 9.44 | 379.0 |
| Qwen | 81.69 | 49.79 | 49.65 | 55.11 | 47.78 | 7.22 | 28.33 | 324.0 |
| KnowLine | 89.17 | 53.61 | 53.54 | 62.80 | 51.67 | 10.56 | 30.74 | 237.7 |
| Ettin + Qwen | 81.68 | 51.04 | 50.97 | 55.59 | 49.03 | 6.48 | 23.15 | 339.0 |
| Ettin + KnowLine | 89.68 | 64.86 | 64.86 | 71.00 | 63.33 | 19.07 | 41.67 | 221.0 |

State metrics use 480 histories, 240 causal pairs. Copying the initial state scores 5.63%. Every executed Prism path matched deterministic simulation on predicted inputs. Gold actions were not measured separately. Giving Ettin correct states and names lifts sum answers to 97.22%, locating most failures upstream of the readout. Misclassifying single-participant events as two-participant actions often invalidates the entire trajectory.

[Post-hoc typed decoding](../checkpoints/ray-v18.3/typed.json) limits operations using mention count, quantities and candidate types. With this 18.2 decoder on both versions, six-step accuracy rises from 67.87 to 77.36% for the Qwen cascade and 68.33 to 76.48% for the KnowLine cascade. Qwen cascade sum accuracy reaches only 41.11%. This control leaves the primary 18.3 scores unchanged. Enable it with `constrained=True`. Next test unseen sentence structures, variable quantities and mixed unary and binary events before promoting any router.

### Runtime

One H100 80 GB job used $0.422 in credits and $0 billed. The client timed out waiting for final logs, all files passed checksum verification and the detached container was stopped. Recorded wall time was 308 s. Parser timing uses prepared tokens through host logits, 4 warm-ups and 40 six-action requests at seed 17. It excludes text processing and Prism. Training time sums three heads per encoder, excluding feature extraction.

| Encoder | Parameters including Prism | Trainable | Training s | Parser p50 / p95 ms |
|---|---:|---:|---:|---:|
| Ettin | 17,006,960 | 111,376 | 11.29 | 5.00 / 5.08 |
| Qwen | 4,540,692,080 | 410,896 | 10.86 | 46.44 / 47.14 |
| KnowLine | 4,540,692,080 | 410,896 | 10.85 | 46.41 / 46.62 |

Each cascade shares one Prism and totals 4,557,600,896 parameters with 522,272 trained in separate heads. On one arm64 CPU thread Ettin took 7.33 / 7.62 ms including text processing and execution when applicable. Answers and abstentions agreed with the H100 replay for all 1,920 requests at seed 17.

[Metrics and paired intervals](../checkpoints/ray-v18.3/metrics.json) · [CPU timing](../checkpoints/ray-v18.3/cpu.json) · [Usage](../checkpoints/ray-v18.3/usage.json) · [Checksums](../checkpoints/ray-v18.3/checksums.json)
