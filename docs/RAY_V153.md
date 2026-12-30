# brizolite Ray Nova-15.3 · Semantic Routing

## Protocol fixed before training

Seed 17. One detached H100 job on ihky1, 900 s, zero retries, $1.44 reserve with confirmed zero spend cap. The confirmed $5 floor less $0.9614, $1.9726 and $0.0993 metered since then leaves at least $1.96. Frozen [Nova-15](RAY_V15.md) Qwen3-0.6B backbone, merged adapter, direct and verifier heads. Reuse [Nova-15.2](RAY_V152.md) template coefficients and rerun its original mixture as a control with the same hidden states.

Primary endpoint is learned single-route macro accuracy on 320 fresh public decisions versus Nova-15.2 and live Jev 1.16 Choice. Four equal blocks on SUBJ subjectivity, TweetEval irony, BBC news topic (first 320 characters cut to a word boundary), and HellaSwag validation endings. Class-balanced except HellaSwag. All prompts capped at 235 direct tokens. Include Direct, Verifier and fixed syntax routing. Use 5,000 paired within-block resamples, conditional on one seed. [Revisions, licenses and SHA-256](../checkpoints/ray-v15.3/external.json). Research only. No official leaderboard comparisons.

1. Learn fidelity from aligned and corrupted question–answer–claim triples with withheld names, verbs and objects. Measure false accepts and false rejects on held-out vocabulary. Reuse the conservative syntax check before this classifier.
2. Exclude original predictions from the fidelity check and from the inference selector. Agreement with a previous answer is not evidence that a claim means the same thing.
3. Learn to select Direct, original verification or rewritten verification using question prefixes, lexical overlap, input sizes, uncertainty option, template and fidelity features. Fit to correctness and correct-answer mass of frozen experts on training cases only. The classification target uses 85% correctness and 15% correct-answer probability.
4. Include generated negation, ambiguous referents, missing information and causal roles. Hold out new templates for each. Report 320 new synthetic cases and 320 previous cases separately from real text.
5. Preselect one method and run its sequences together. Time it against Nova-15.2 on the same GPU. Cache all experts for training and evaluation, but use actual selected-only execution for latency and local inference.
6. Score the fresh public examples against Jev using the same options. Keep 2,240 preceding public decisions separate. No Jev scores or evaluation labels in the GPU job.

[Input generator](../experiments/ray153_pack.py) combines pinned [public datasets](RAY_TRAIN.json), [BIG-bench](RAY_TASKS.json) and generated scenes. Limit each public source to 2,200 cases. Exclude matching evaluation contexts and split by normalized context or question. Use 37,097 training decisions and 3,853 reserved for temperature scaling. Prior exposure by the parent is possible. [Source counts and hashes](../checkpoints/ray-v15.3/data.json). New synthetic cases test only a few patterns across names. Keep the existing CLI.

## Results

[Full scores and intervals](../checkpoints/ray-v15.3/summary.json) · [Per-case outputs](../checkpoints/ray-v15.3/predictions.json) · [Jev responses](../checkpoints/ray-v15.3/jev.json)

| Model | Subjectivity /80 | Irony /80 | BBC /80 | Endings /80 | Fresh /320 | Prior /2240 |
|---|---:|---:|---:|---:|---:|---:|
| Nova-15.3 single route | 58 | 40 | 73 | 31 | 202 | 1438 |
| Nova-15.2 mixture | 50 | 49 | 73 | 37 | 209 | 1470 |
| Nova-15 Direct | 54 | 45 | 69 | 31 | 199 | 1477 |
| Nova-15 Verifier | 58 | 48 | 73 | 38 | 217 | 1431 |
| Verifier with rewrites | 55 | 40 | 71 | 38 | 204 | 1408 |
| Rewrite where structurally possible, otherwise Direct | 55 | 40 | 71 | 31 | 197 | 1452 |
| Same with fidelity filter | 55 | 40 | 71 | 31 | 197 | 1452 |
| Jev 1.16 Choice | 49 | 70 | 78 | 63 | 260 | 1927 |

Compared with Nova-15.2 the primary result is −2.19 pp, 34 gains and 41 losses, paired 95% interval −7.50 to +2.81 pp. Versus Jev the difference is −18.13 pp (−23.75 to −12.81). Prior accuracy fell 1.43 pp (−2.81 to −0.04) versus Nova-15.2. The strongest local control on the new panel is the original verifier. All outputs were valid. Chance is 36.25% and the post-hoc majority answer position per block gets 41.56%. Multiclass Brier is .506 for the single route, .448 for Nova-15.2 and .285 for Jev. Top-label ECE is .124, .087 and .117 respectively. Calibration and transfer give no basis for CLI promotion.

### What the router learned

The [routing audit](../checkpoints/ray-v15.3/routing_audit.json) reproduced all 320 preselected routes locally. Each task had a single fixed question, and within each task every example took the same path. The original verifier handled SUBJ and BBC, the rewritten verifier handled irony and Direct handled HellaSwag. Changing just the question to one additional paraphrase per task switched the path on 240/320 items. All alternate prompts chose Direct. These are route changes only, not evaluated answer changes. The test was added after examining scores. Four question pairs cannot establish the rate across unrestricted language.

The checker got 768/768 held-out lexical substitutions correct after 7,680 generated examples. On [12 hand-written pairs](../checkpoints/ray-v15.3/audit.json), it accepted only one valid rewrite and zero invalid ones, ranking the valid alternative higher in eight pairs. It is conservative outside its grammar and accepted all 240 structural proposals on the primary panel. The syntactic and filtered controls made identical decisions there. This check is not a general entailment model.

| Synthetic set | Nova-15.3 correct /320 | Nova-15.2 correct /320 | Nova-15.3 all four /80 | Nova-15.2 all four /80 |
|---|---:|---:|---:|---:|
| Previous role reversals | 242 | 191 | 35 | 24 |
| New scenarios | 260 | 277 | 46 | 60 |

New scores are 69/80 on negation, 80/80 on referents, 75/80 on causality and 36/80 on insufficient evidence. The last group keeps the same target when names swap. Without the router, using structural rewrites with Direct fallback gave 307/320 on previous scenarios but just 224/320 on the new ones. Test more question families per domain and hold out complete phrasing families before considering a larger router.

## Cost and speed

[Modal run](https://modal.com/apps/ihky1/main/ap-3EFK1yNw6cGIT5nvixjj0q) · [Measurements](../checkpoints/ray-v15.3/training.json). One H100 80 GB, 104.87 s including feature extraction, CPU fitting on the Modal worker and timing. Fitting and calibration took 1.95 s. Peak GPU allocation 3.07 GB. Metered $0.15815447 in credits, billed $0. The independent Jev API reported 123,363 input tokens with network p50/p95 of 357/568 ms for 320 requests and four workers. No direct server speed comparison.

The new model uses a frozen 596,049,920-parameter Qwen with the merged Nova-15 adapter, 134,022 direct and 133,377 verifier parameters, 456 fixed template coefficients and 7,476 newly trained parameters (225 checker, 7,251 selector). Active bundle total 596,325,251 including coefficients. The old gate and distilled head are required only for the control.

The single route used 800 sequences versus 2,080 for the mixture over the fresh panel. GPU p50/p95 were 30.14/38.08 ms versus 30.04/36.58 ms. Both batched all selected sequences per decision, alternated order on the same H100, BF16, five warmups then 80 timed examples across the four tasks. Includes CPU route classification for Nova-15.3 and device synchronization. Excludes tokenization, feature preparation and template generation. Fewer input sequences did not reduce single-request latency. Throughput under load, eight-request timing, cold start and RSS were not measured.

## Reproduction

Use the Nova-15 base and training caches, Nova-15.2 template and control weights and previous raw panels. Fetch public test files at the revisions in external.json into runs/ray153 with the task key as basename and the original file extension. Place the corresponding Hugging Face dataset metadata beside them as key.json. Verify hashes before rebuilding. Live Jev results are cached and do not need another API call. Use a fresh volume name for an independent run. Check the free budget before launching.

```sh
python -m experiments.ray153_data
python -m experiments.ray153_pack
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray153
cp runs/ray153/verified/* checkpoints/ray-v15.3/
python -m experiments.ray153_eval
python -m experiments.ray153_audit
```

[Research inference](../experiments/ray153_predict.py) uses one Qwen forward pass for the selected method. The local wrapper inherits a 256-token cap. Some longer training or historical examples use a wider window on Modal. The local smoke test reproduced route and choice for one example per new public task.

```python
from experiments.ray153_predict import Routing
model = Routing()
case = ("Jo left after Lee.", "Who left first?", ["Lee", "Jo"])
method, prompts = model.prepare(*case)
probabilities = model.choose(*case)
```
