# brizolite Ray Pulsar-18.1 · Latent World Reasoning

## Preregistered design

Primary endpoint for each parent is Prism minus plain macro Choice accuracy on six fresh families. Average within family then over families and matched seeds 17, 29 and 43. Use 5,000 paired, within-family bootstrap samples retaining full triples and all seed predictions together. Intervals describe sampled cases conditional on these templates and seeds. Also report each seed. The two Pulsar-18 parents run with causal repeated prompts in the same BF16 jobs. No test labels, evaluation states or evaluation action IDs are sent to Modal.

1. Read the frozen Pulsar-18 hidden vectors at line endings in the first state turn, before the question or repeated input. A recurrent module keeps four 96-dimensional slots and conditions a bounded logit correction on them and the final text representation.
2. On the Prism arm only, align projected post-action slot vectors with the frozen [Prism Nano-0.11](RAY_V104.md) JEPA predictor using cosine distance weighted 0.5. Prism sees gold pre-states and actions during training. Neither is supplied to Ray. No Prism or alignment projection is required at inference.
3. Both arms receive simulator state cross-entropy (0.35) and source and destination index supervision (0.15). Slots refer to entities in order of introduction. The state decoder and binding probes are shared across steps.
4. Pair 4,096 three-step stories with equivalent versions changing question and command wording. Include answer CE and 0.25 times Jensen-Shannon divergence between paired predictions.
5. Freeze the entire parent, replay 2,048 previous training examples with temperature-2 KL to its logits (0.75) and label CE (0.15). Train only the tracker for six epochs, 64 paired scenarios plus 64 replay samples per update, AdamW 0.00055. Fit temperatures on the separate prior 512 calibration records. Preserve the parent temperatures for controls. Replay uses one read, training stories and evaluation use the repeated prompt.
6. Test 60 triples in each of four six-step families with held-out city names, command templates, Ukrainian, sums or conditional actions. Test 120 WinoGrande and 120 WiC validation cases excluding the 14.3 and 16.1 panels. These are familiar public sources with new records. Recheck all 2,600 Pulsar-18 cases separately. Primary comparisons concern the extra Prism signal within this shared architecture.

One bounded Modal job on ihky1, two H100-class GPUs, 2,200 seconds, no retries. Reserve $7.50 within the $30 confirmation less $1.015 and $1.538 metered since, zero spend cap. Both arms reuse the same frozen features, with identical initialized trackers and batch order per seed.

[Generator](../experiments/ray181_data.py) · [Data and teacher hashes](../checkpoints/ray-v18.1/data.json) · [Parent protocol and provenance](RAY_V18.md) · [Training](../experiments/ray_v181.py) · [Launcher](../experiments/modal_ray181.py)

## Outcome

Keep Pulsar-18. Adding Prism supervision to the tracker changed macro transfer by −0.88 percentage points for Qwen (paired 95% interval −1.94 to +0.15) and −0.03 points for KnowLine (−0.83 to +0.76). Neither interval establishes a gain. The Qwen contrast was negative for each seed. The KnowLine contrast changed sign. The Prism versions also trailed their respective unmodified Pulsar-18 parents by 2.11 and 1.94 points. On KnowLine the share of entirely correct triples fell 6.53 points versus the parent (−10.56 to −2.64). The plain tracker lost 6.25 points on that comparison.

[Metrics, per-seed runs and intervals](../checkpoints/ray-v18.1/metrics.json) · [Qwen predictions](../checkpoints/ray-v18.1/base-predictions.json) · [KnowLine predictions](../checkpoints/ray-v18.1/know-predictions.json) · [All weights](../checkpoints/ray-v18.1/) · [Checksums](../checkpoints/ray-v18.1/checksums.json)

### New transfer

Every arm answered all 3,560 inputs. Rates below are percentages averaged over runs, without ensembling. Parent means one matched Pulsar-18 run. The two parent models already contain the previous adapters. The fresh endpoint averages four synthetic families (180 requests each) and two public families (120 each). Uniform choice gives 33.33%, per-family majority position gives 37.22%.

| Model | Macro | Badges | Ukrainian | Sum | Conditional | WinoGrande | WiC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen · parent | 44.86 | 31.11 | 30.56 | 40.00 | 33.33 | 70.00 | 64.17 |
| Qwen · plain | 43.63 | 27.41 | 34.81 | 35.19 | 30.74 | 70.00 | 63.61 |
| Qwen · prism | 42.75 | 26.11 | 32.96 | 32.96 | 30.56 | 70.00 | 63.89 |
| KnowLine · parent | 60.69 | 35.00 | 36.67 | 55.56 | 77.78 | 87.50 | 71.67 |
| KnowLine · plain | 58.78 | 40.74 | 35.93 | 47.41 | 68.33 | 88.33 | 71.94 |
| KnowLine · prism | 58.75 | 40.74 | 34.26 | 47.22 | 70.56 | 88.33 | 71.39 |

### Robustness and retention

Both wordings, both facts and all three are joint correctness over 240 triples. Flip is an answer change after rephrasing. Prior refers to the previous six-family macro. Retention uses the earlier 640 cases. Choice covers 600 S1MB examples and ECE pools all 960 fresh decisions. Noul and Score errors, raw and calibrated NLL and per-task results are in the metrics file.

| Model | Both wordings | Both facts | All three | Flip ↓ | Prior | Retention | Choice | ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen · parent | 17.08 | 2.92 | 1.67 | 56.67 | 65.65 | 83.44 | 71.17 | 10.06 |
| Qwen · plain | 20.56 | 3.61 | 2.36 | 42.92 | 65.99 | 83.49 | 71.78 | 8.67 |
| Qwen · prism | 21.53 | 3.61 | 2.08 | 35.42 | 65.93 | 83.33 | 71.78 | 10.22 |
| KnowLine · parent | 41.67 | 35.00 | 30.00 | 27.08 | 79.12 | 87.34 | 91.00 | 12.40 |
| KnowLine · plain | 38.75 | 27.92 | 23.75 | 26.81 | 78.06 | 87.14 | 91.11 | 13.87 |
| KnowLine · prism | 39.17 | 28.06 | 23.47 | 27.92 | 78.40 | 87.03 | 91.39 | 12.94 |

### Where the state is lost

[Qwen traces](../checkpoints/ray-v18.1/base-diagnostics.json) · [KnowLine traces](../checkpoints/ray-v18.1/know-diagnostics.json)

Prism predicted 100% of individual next-slot values on the training transitions when given gold actions and pre-states. This is a teacher alignment check with privileged inputs. The following diagnostics decode Ray states from raw text on the 720 fresh synthetic requests. The first two views share the same state sequence. Binding measures both argument positions. Slot accuracy averages steps 1–6. Changed requires all four values correct at steps where the true state changed. Final and all steps require exact four-slot matches. Causal pairs require exact final states for the original and modified stories.

| Model | Binding | Initial slots | Slots | Changed | Final | All steps | Causal pairs |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen · plain | 18.21 | 24.48 | 15.83 | 0.02 | 0.00 | 0.00 | 0.00 |
| Qwen · prism | 18.92 | 24.27 | 16.33 | 0.05 | 0.00 | 0.00 | 0.00 |
| KnowLine · plain | 25.80 | 34.38 | 25.14 | 0.37 | 0.14 | 0.00 | 0.00 |
| KnowLine · prism | 23.53 | 34.02 | 25.39 | 0.51 | 0.05 | 0.00 | 0.00 |

An oracle that copies the initial state gets 36.63% of slot values, 3.34% of changed states and 5.69% of final states right. All-step and causal-pair copy accuracy are zero. The initial text already transfers poorly. With Prism, decoded slot accuracy falls from 24.27% to 14.61% on Qwen and 34.02% to 20.02% on KnowLine by step six. These probes cannot establish that the main language model lacks state information. The residual decision can use its existing text representation, bypassing inaccurate slots. Even a lower wording flip rate can coincide with more consistently wrong answers.

### Post-hoc input isolation

[Diagnostic](../experiments/ray181_oracle.py) · [Per-step and per-seed scores](../checkpoints/ray-v18.1/oracle.json)

We ran the frozen Nano-0.11 transition network on CPU with hard updates on 480 unique six-step histories, excluding the repeated paraphrase. Every run received the correct operation type and amount. Replace either the initial four values or the source and destination indices with the Ray probe outputs. Percentages below measure exact final state, averaged over three seeds. Neither the oracle nor these substitutions appear in Ray's decision path.

| Ray probe source | Ray initial values only | Ray argument indices only | Both from Ray |
|---|---:|---:|---:|
| Qwen plain | 0.63 | 2.92 | 0.00 |
| Qwen Prism | 1.25 | 2.43 | 0.00 |
| KnowLine plain | 1.18 | 3.54 | 0.07 |
| KnowLine Prism | 1.32 | 4.24 | 0.00 |

With both correct inputs Prism got every state right on all 480 histories (2,880 updates). Copying the initial values reached 5.63% final accuracy. Neither learned input alone sufficed. Even the best initial decoder matched all four starting values only 0.69% of the time. This isolates a failure at the text-to-slot interface in this implementation. It does not measure free-form command parsing by Prism or general world modeling. Held-out length, wording, domain and language change together. Test shorter sequences, token-level entity pointers and explicit value extraction before adding more transitions.

### Resources

[Modal job](https://modal.com/apps/ihky1/main/ap-4O1nIggEHBtAWaXGhE7tzV) · [Usage](../checkpoints/ray-v18.1/usage.json) · [Qwen timings](../checkpoints/ray-v18.1/base-training.json) · [KnowLine timings](../checkpoints/ray-v18.1/know-training.json)

One job used two H100 80 GB GPUs in parallel. Modal preempted the first container during encoding and restored the same input. Elapsed time including replacement was 495 seconds, $1.24919 in credits and $0 billed. The successful encoding took 197.07 s on Qwen and 196.68 s on KnowLine. Training on cached features took 3.39–3.65 s per tracker, excluding teacher extraction. Peak allocated memory reached 13.29 GiB during encoding and 9.41 GiB during cached training. Each frozen parent has 4,540,851,486 parameters. The plain tracker trains 1,448,154 parameters and Prism supervision trains 1,472,986 including a disposable 24,832-parameter projector. Both served variants total 4,542,299,640 parameters. The shared Prism teacher has 98,144 frozen parameters.

Four warmups and 40 matched S1MB single requests from prepared token IDs through selection, seed 17. Peak memory includes cached features. Measurements run in fixed order with a shared parent, so small differences do not establish an inference speedup. Tokenization, cold start, CPU and eight-question latency are unmeasured.

| Model | p50 ms | p95 ms | Peak GiB |
|---|---:|---:|---:|
| Qwen · parent | 72.36 | 104.73 | 9.51 |
| Qwen · plain | 62.38 | 90.33 | 9.56 |
| Qwen · prism | 61.74 | 89.72 | 9.60 |
| KnowLine · parent | 73.09 | 105.94 | 9.51 |
| KnowLine · plain | 63.04 | 91.34 | 9.56 |
| KnowLine · prism | 63.36 | 91.95 | 9.60 |

## Reproduction and limits

Rebuild after [Pulsar-18](RAY_V18.md) with its local token cache, plus the two validation files and archived exclusion lists in runs/ray143 and runs/ray161. Source revisions and file hashes are in data.json. Run `python -m experiments.ray181_data` in an isolated copy. The launcher requires a fresh volume, available credits and a verified zero spend cap. Copy verified seed181 files into the versioned directory before `python -m experiments.ray181_eval`. The [scorer](../experiments/ray181_eval.py) checks the entire test digest and all returned hashes.

The [inference loader](../experiments/ray181_predict.py) uses the matching full parent, previous LoRA and decision head, plus one new tracker checkpoint. It retains the [Pulsar-18 option order and text protocol](RAY_V18.md#reproduction-and-interpretation). Choose `arm="base"` for Qwen or `"know"` for KnowLine. Use `mode="plain"` or `"prism"`. No production defaults changed. The raw text of each initial state and event belongs on its own line. The [boundary rule](../experiments/ray181_format.py) takes up to seven line ends in the first user turn. A paragraph without newlines is a single observation. This is within-request tracking. It has no persistent memory across requests.

```python
from experiments.ray181_predict import load

decide = load("/path/to/Qwen3.5-4B", arm="base", mode="plain", seed=17, device="cuda")
result = decide("choice", "A=2, B=1, C=4, D=3.\nSwap A and B.\nMove 1 from B to C.",
                "How many units remain at B?", ["0", "1", "2", "3"])
```

All slots support integer states 0 through 7. A single shared recurrent cell updates each slot from its own learned projection of the causal text representation. A separate probe decodes the acting pair. Swaps accept either order. The readout combines the four slot vectors with the final prompt representation. The alignment projection is training-only. The plain control receives the same gold state and role supervision, so the comparison isolates the additional learned transition targets. It cannot answer whether any world supervision beats a matched answer-only training budget. Replay examples have exposed labels from prior training. The public tasks are validation records, and earlier pretraining exposure is unknown. Use these research artifacts under the upstream source restrictions.
