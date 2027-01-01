# brizolite Ray Nova-16.2 · Adaptive Fine-Tuning

## Protocol fixed before training

Primary endpoint is eight-block macro accuracy on 640 fresh questions vs [Nova-16.1 Gold](RAY_V161.md). Preselect the Nimble-gated variant. Compare with plain Qwen3.5-9B guidance and no teacher. Report all three regardless of ranking. Use 5,000 paired within-block bootstrap draws on one seed (17). Separately report 3,200 prior public cases, 640 synthetic cases and six complete English S1MB Choice tasks. No new TypeSafe API calls. Published Jev 1.13 task scores are an external comparator only. No private prompts, Jev outputs, S1MB targets or test labels enter training.

1. Fold the [Nova-16](RAY_V16.md) adapter into Qwen3-4B, freeze Gold's correction head and backbone, then update rank-8 Q/V adapters in the top eight transformer blocks. No new lower-layer updates. Merge the new weights for inference.
2. Rerun Gold on the same GPU, inputs and scorer. Match the three new runs by starting weights, seed, batch order and one epoch. AdamW, peak LR 2e-5 with warmup and decay, batch 48 grouped by width and length.
3. For parent-correct items only, penalize a drop below the smaller of the original logit margin and 0.5. Weight 0.5. No penalty for maintaining a sufficient margin.
4. Compare [Bespoke-Nimble-9B](https://huggingface.co/bespokelabs/Bespoke-Nimble-9B) with its unadapted [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) base. Each uses its native prompt. Before any student update, require at least 72/128 correct and at least Gold accuracy per training source on 512 reserved examples. For qualifying sources only, use soft targets on teacher-correct examples among 2,048 candidates with temperature two and 25% weight. Other rows use hard labels. Keep calibration separate (2,048 examples).
5. Add 2,048 training examples each from science QA, grammar, sentiment and duplicate questions. Replay 4,096 focus examples and 4,096 broad examples from Nova-16.1. The 16,384 examples make up a second adaptation stage on top of Gold's 100,000. [Sources and licenses](../checkpoints/ray-v16.2/external.json) · [Teachers](../checkpoints/ray-v16.2/teachers.json) · [Input hashes](../checkpoints/ray-v16.2/data.json).
6. Evaluate six MMLU subjects, SWAG and RTE (80 each). Secondary [S1MB](https://huggingface.co/spaces/hotchpotch/S1MB-leaderboard) evaluation uses the active test split of ARCT, BoardGameQA, Corr2Cause, LoNLI, MIQA and Temporal NLI (100 each). Preserve state JSON, instructions, candidate order and target IDs. No training or calibration on S1MB. The 600 cases form a subset, with no official rank.

One H100, ihky1, confirmed zero spend cap and at least $2 free. Reserve $1.76 for 1,100 seconds at $0.0016/s, one job, zero retries. Teacher choice changed from a prospective larger general model to a matched 9B pair to isolate the practical value of a System One teacher. Differences include prompt format.

## Findings

**Keep Gold as the baseline.** The preselected Nimble student changed three of 640 answers. Two correct answers became wrong and one error became a different error. Its accuracy moved by −0.31 percentage points, paired 95% interval −0.78 to 0.00. The two distilled students picked identical answers on all 640 cases. Previously seen public tasks showed a small inconclusive change (+0.13 points, −0.38 to +0.62 for Nimble). These intervals are conditional on this sample and a single seed. Repeated comparisons are exploratory.

| Student | Fresh /640 | Fresh % | ECE10 % ↓ | Prior /3,200 | Prior % | S1MB /600 | S1MB % |
|---|---:|---:|---:|---:|---:|---:|---:|
| Gold | 479 | 74.84 | 2.78 | 2,396 | 74.88 | 340 | 56.67 |
| Adaptive, no teacher | 477 | 74.53 | 2.78 | 2,403 | 75.09 | 340 | 56.67 |
| Adaptive + Nimble | 477 | 74.53 | 2.59 | 2,400 | 75.00 | 338 | 56.33 |
| Adaptive + Qwen3.5 | 477 | 74.53 | 2.82 | 2,398 | 74.94 | 339 | 56.50 |

Every student returned valid choices. Random guessing averages 28.13% on the fresh panel. Always picking the most frequent correct position in each block with hindsight gives 35.94%. Accuracy declined by one case each on logical fallacies and marketing. On the synthetic retention panel all variants solved 158/160 scenarios, 318/320 rephrasing pairs and 278/280 required context changes. Near-ceiling synthetic results do not generalize to the new logic cases.

| Teacher screen, correct /128 | Gold | Plain Qwen3.5 | Nimble |
|---|---:|---:|---:|
| Science | 115 | 117 | 122 |
| Grammar | 94 | 107 | 109 |
| Sentiment | 109 | 119 | 118 |
| Duplicate questions | 104 | 97 | 105 |
| Total /512 | 422 | 440 | 454 |

Nimble was better on the screen but its student received only 1,773 soft targets vs 1,358 with Qwen3.5. The rest were hard labels. Raw teacher scores on the separate fresh 640 were overwritten by student results under the same keys in this run. The writer now prefixes teacher keys for future runs. The gate counts, training targets and student scores were unaffected. The screen does not establish a general teacher ranking.

The [diagnostic](../checkpoints/ray-v16.2/diagnostics.json) compares raw score differences before temperature calibration. The median Gold top-two margin was 1.67 logits. The median largest pairwise score shift was only 0.31 for Nimble vs Gold and 0.041 between students with different teachers. The update rarely reversed the leading decision. The experiment cannot separate the effects of the learning rate, limited coverage, frozen Gold head and restricted layer selection.

| S1MB correct /100 | Gold | Ray + Nimble | Published Jev 1.13 |
|---|---:|---:|---:|
| ARCT | 62 | 62 | 95 |
| BoardGameQA | 42 | 41 | 61 |
| Corr2Cause | 31 | 31 | 40 |
| LoNLI | 74 | 73 | 91 |
| MIQA | 89 | 89 | 94 |
| Temporal NLI | 42 | 42 | 68 |

The gap to Jev was 18.50 points on the six sets. ARCT and temporal inference were the largest gaps. Corr2Cause is close to three-way chance. Next, measure stronger updates on development-only margin changes and independent logic examples before another test. Keep S1MB test-only.

## Runtime and artifacts

[One NVIDIA H100 80 GB job](https://modal.com/apps/ihky1/main/ap-XwX7z0xLpaf6afDhcegmUE), 316.53 seconds in the training script. Modal reported $0.455 in job usage covered by credits, $0 billed. Both teachers used 9,409,813,744 parameters with the adapter folded. Their combined peak GPU allocation was 22.10 GiB. All students have 4,023,130,374 inference parameters after merging. Each training arm added 655,360 trainable parameters, 344 steps and peak allocation 17.30 GiB. Gold was frozen.

| Student | Training s | One p50 / p95 ms | Eight p50 / p95 ms | Peak GiB one / eight |
|---|---:|---:|---:|---:|
| Gold | — | 27.94 / 38.21 | 35.31 / 42.70 | 7.60 / 7.71 |
| Adaptive | 37.16 | 21.57 / 21.77 | 26.35 / 35.77 | 7.63 / 7.74 |
| Nimble student | 36.60 | 21.28 / 21.73 | 26.39 / 35.63 | 7.63 / 7.74 |
| Qwen3.5 student | 36.85 | 21.47 / 21.67 | 26.41 / 38.18 | 7.63 / 7.74 |

Five warmups then 64 individual calls and 16 batches of eight on matched prompts spanning the first 32 blocks. Timed from prepared GPU IDs to CPU index. Excludes tokenization. Fixed order, identical merged graph and one run prevent a speedup claim. Jev latency, hardware and memory are unmeasured.

[Scorecard](../checkpoints/ray-v16.2/metrics.json) · [Raw timing and gates](../checkpoints/ray-v16.2/training.json) · [Student predictions](../checkpoints/ray-v16.2/predictions.json) · [Adapters and hashes](../checkpoints/ray-v16.2/)

## External reference and limits

The [S1MB English test release](https://huggingface.co/datasets/hotchpotch/S1MB-english-v1/tree/10bcb8c6916b98b966cc1f03aab1781a7c354b4c) and [published measurements](https://huggingface.co/datasets/hotchpotch/s1mb-result/tree/f30d776d891811c555a5546fb96acc3d791a7826) are separate. Verify all 600 case and decision IDs against published Jev 1.13 by task. Only task aggregates enter the comparison. The leaderboard's full adjusted scores, Noul, Score, vision and Japanese tasks are outside this subset. Each Choice target here has one correct option. The unweighted mean of target mass at the top choice equals accuracy across these six equally sized tasks. Published renderers, data revisions, precision and hardware can differ. Matching IDs do not prove byte-identical historical inputs.

| Public run | Six-task mean |
|---|---:|
| Jev 1.13 | 74.83% |
| Jev 1.14 preview | 76.50% |
| Bespoke Nimble 9B | 69.67% |
| Bespoke Nimble 9B v3 | 71.33% |
| OpenJev 27B BF16 | 76.50% |
| KnowLine-4B-Gen5.5 | 91.50% |

[Recomputed means](../checkpoints/ray-v16.2/references.json) from the published viewer snapshot. Nimble's public run may use a different revision. KnowLine declares related training splits for BoardGameQA, Corr2Cause and Temporal NLI and uses a repeated read. Its figure is an exploratory reference. These numbers cannot rank general intelligence.

Original test sources under the S1MB release include [ARCT](https://huggingface.co/datasets/tasksource/arct) and [Temporal NLI](https://huggingface.co/datasets/tasksource/temporal-nli) under Apache 2.0, [LoNLI](https://huggingface.co/datasets/tasksource/lonli) and [Corr2Cause](https://huggingface.co/datasets/tasksource/corr2cause) under MIT, [MIQA](https://huggingface.co/datasets/tasksource/miqa) and [BoardGameQA](https://huggingface.co/datasets/tasksource/Boardgame-QA) under CC BY 4.0. Use the S1MB task transformations with their original criteria order, rendered as a letter choice. [Hashes](../checkpoints/ray-v16.2/s1mb.json). No raw benchmarks redistributed.

Both teacher checkpoints are labeled [Apache 2.0](https://www.apache.org/licenses/LICENSE-2.0). Their local inference avoids a service fee. Training data rights remain separate. Research only. [TypeSafe's published customer agreement](https://typesafe.ai/legal/mca) section 3.3(b) explicitly restricts distillation and use for similar product development. This study makes no new calls to that service.

## Reproduction

Use an isolated workspace with the previous token pack, raw evaluation panels, original 4B adapter and Gold head. Run the following modules from the project root using the local research environment.

1. Run `python -m experiments.ray162_sources` to verify the two teacher revisions and obtain their tokenizers and the pinned public splits. The pinned small-choice prompt builder runs locally. No remote Python code is imported in the GPU job.
2. Run `python -m experiments.ray162_s1mb`, `python -m experiments.ray162_reference` and `python -m experiments.ray162_data`.
3. The [launcher](../experiments/modal_ray162.py) requires a verified free budget, a fresh volume on reproduction and the zero-spend flag. The [training code](../experiments/ray_v162.py) verifies the weights and packed inputs. Copy only verified files to the versioned artifact directory in the isolated workspace. Run `python -m experiments.ray162_eval` for the [offline scorecard](../experiments/ray162_eval.py).
4. The [research loader](../experiments/ray162_predict.py) uses the pinned local Qwen3-4B, the Nova-16 adapter, the Gold head and one upper-layer adapter. CPU float32 can differ at near ties. Neither teacher is needed for inference. No changes to CLI or Inspector defaults.
