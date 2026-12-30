# brizolite Ray Nova-15.1 · Hypothesis Learning

## Locked protocol

One seed (17), one H100 in ihky1, 2,200 seconds, no retries. Reserve $3.52 against the $5 floor less $0.9614 metered for Nova-15, with the confirmed zero spend cap. No Jev requests or fees. Use [Nova-15](RAY_V15.md) Qwen3-0.6B foundation LoRA as parent.

Primary outcome is macro accuracy on the existing 1,920 public choices (24 equal blocks, repeated domains) versus both Nova-15 routes and cached Jev 1.16 Choice. Keep the 320 latest and 1,600 earlier cases separate too. The panels informed prior research. They measure retention and transfer within familiar benchmarks. No test labels sent to training. Pair by item with 5,000 bootstrap resamples within block. Report accuracy and calibration before and after the residual head.

Secondary test uses 80 new synthetic situations × two directions × two wordings, 320 decisions, held out from training. Compare with both parent paths, including both wordings correct, both directions correct, and all four correct. A context-blind deterministic policy cannot get both directions right. This probe uses only four new scenarios, each with twenty name pairs. Jev is measured on the public panel only.

1. Compile question and answer into a claim with [syntax rules](../experiments/ray151_format.py). Fall back to an explicit answer statement. Score Yes minus No for each option independently.
2. [Pack](../experiments/ray151_pack.py) 599,672 candidates from the same 200,000 decisions as Nova-15 plus 400,328 candidates from 200,164 generated decisions. Use [source manifests](RAY_TRAIN.json), [BIG-bench revisions](RAY_TASKS.json) and [input hashes](../checkpoints/ray-v15.1/data.json). Research only.
3. Qwen3-4B-Instruct-2507 writes slot paraphrases. Instantiate matching true and false claims by switching the name. The teacher controls the wording and the simulator provides truth. Surface checks cannot guarantee meaning preservation.
4. [Generator](../experiments/ray151_data.py) varies ordering, causality, negation and object binding. Alternate the target role, shuffle answers and hold out test names and templates.
5. Check causal dependence on context by exchanging the two names while keeping the options and question fixed.
6. Measure transfer across question phrasings and domains separately from the public panel.

Update Q/V adapters on the first 16,384 shuffled decisions and teacher pairs, then cache frozen features and train a fresh verification head for three epochs on the million candidates. Use equal binary and ranking loss. Fit temperature on the same 4,096 reserved public decisions as Nova-15. No per-domain routing or teacher at inference.

## Additional transfer check

Before inspecting results, add [a CPU test](../experiments/ray151_transfer.py) on [financial news](https://huggingface.co/datasets/zeroshot/twitter-financial-news-sentiment) and [counterfactual reviews](https://huggingface.co/datasets/mteb/amazon_counterfactual). Use locally pinned train splits outside the Nova-15 and Nova-15.1 training quotas. These are exploratory held-out sources, not official test scores. Sample 120 distinct texts per source, balanced by class, 30–150 characters. Use two phrasings per text. Compare the parent direct route, parent verifier, same verifier with new syntax, and the full new model. Report paired intervals resampling texts within each source. Exact base pretraining exposure is unknown. Use FP32, four CPU threads. No tuning on these cases.

## Reproduction

Prepare the same base and data caches as [Nova-15](RAY_V15.md), including the external panels. Retain the frozen teacher.json in the checkpoint directory. Use an empty local run directory and a fresh Modal volume name. The packer refuses to overwrite an existing pack. The training job uses a dedicated Modal volume.

```sh
mkdir -p runs/ray151 checkpoints/ray-v15.1
python -m experiments.ray151_pack
python -m experiments.ray151_transfer parent
# Check the free budget and zero cap first.
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray151
python -m experiments.ray151_verify
python -m experiments.ray151_transfer student
python -m experiments.ray151_eval
```

[Research inference](../experiments/ray151_predict.py) loads the adapter and head locally. The scalar margin from verify is uncalibrated. Only choice probabilities have temperature scaling. A syntax rule can produce an awkward or inaccurate claim for unsupported questions, especially indirect and yes/no forms.

```python
from experiments.ray151_predict import Hypothesis
ray = Hypothesis()
context = "Ben handed the key to Amy."
scores = ray.choose(context, "Who received the key?", ["Amy", "Ben"])
```

## Label correction before the authorized second job

The first Qwen run generated 992 pairs that passed superficial checks. The teacher often interpreted the instruction to preserve negation as an instruction to add negation. An explicit [semantic audit](../experiments/ray151_audit.py) of the frozen outputs found 226 unchanged pairs, 639 with reversed polarity and 127 ambiguous or non-equivalent pairs. Swap the target and foil for reversed predicates in these exclusive two-person scenes and discard ambiguous pairs. Only 865 reviewed pairs enter the corrected adapter. Lock the teacher file by SHA-256. Start again from Nova-15. Seed, corpus, evaluation and learning settings stay fixed. Preserve the initial scores separately. This correction was made after viewing the first outcomes. One authorized additional H100 job, 1,500 s, no retries and $2.40 reserve from at least $3.29 remaining after the first run.

## Recovery and compute

The [first run](https://modal.com/apps/ihky1/main/ap-tkGzYQ3Nqt8ZRGrIQFaElj) used $0.73942810. Its [affected scores](../checkpoints/ray-v15.1/uncorrected/summary.json) include 1,179/1,920 public choices and 288/320 interventions. These are invalid as evidence for training on correct hypotheses. No invalid weights are distributed.

The [corrected run](https://modal.com/apps/ihky1/main/ap-Xthi137zPGqLNyz5hebSzy) used $0.64129093. It saved the adapter before a network interruption, but the head was not saved. A separately authorized [detached job](https://modal.com/apps/ihky1/main/ap-Efnoo6oBH5Ts1FLqnolsVn) resumed from that exact adapter using NOVA151_RESUME=yes and a 1,000 s bound, repeated feature extraction, and fitted the head. It used $0.59183538. Total $1.97255441 in credits, billed $0. No automatic retries. [Checksums](../checkpoints/ray-v15.1/checksums.json) match the downloaded files and recovered adapter.

Qwen3-0.6B has 596,049,920 parameters. Update 1,146,880 Q/V adapter parameters over 542 steps before merging, then train 133,377 head parameters over 2,349 steps. NVIDIA H100 80 GB, BF16 backbone. [Resumed timing](../checkpoints/ray-v15.1/training.json) is 426.72 s including 419.66 s feature extraction and 2.97 s head training. Peak allocation during resumption was 4.31 GB. Exact adapter time and full corrected peak were lost with the interrupted connection. Teacher generation took 36.54 s in the original job. In teacher.json, pairs refers to generated examples before review. The [review](../checkpoints/ray-v15.1/review.json) controls training.

Synchronized single-decision GPU latency on two-option Yelp cases was 27.22/33.19 ms p50/p95, five warmups then twenty requests, tokenization excluded. Nova-15 verification previously measured 33.02/38.32 ms and direct 35.67/41.83 ms on the same GPU class and prompts from the same cases. Different server allocations, prompts and small samples preclude a general speed claim. Cold start, eight-request batches, CPU RSS and Jev compute latency were not measured.

## Corrected results

[Scores and paired intervals](../checkpoints/ray-v15.1/summary.json) · [Real-text predictions](../checkpoints/ray-v15.1/transfer.json) · [GPU predictions](../checkpoints/ray-v15.1/predictions.json)

| Route | Public /1920 | Brier ↓ | ECE ↓ | New situations /320 | All four /80 | Extra real prompts /480 | Both wordings /240 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nova-15 Direct | 1235 | .444 | .055 | 198 | 20 | 302 | 120 |
| Nova-15 Verifier | 1195 | .473 | .064 | 160 | 21 | 338 | 147 |
| Parent verifier with new syntax | — | — | — | — | — | 282 | 125 |
| Nova-15.1 before head | 1185 | .501 | .114 | 287 | 60 | 323 | 128 |
| Nova-15.1 final | 1159 | .534 | .147 | 286 | 60 | 298 | 114 |
| Jev 1.16 Choice | 1650 | .205 | .057 | — | — | — | — |

The public change versus Direct is −3.96 pp (95% interval −6.56 to −1.41), versus the parent verifier −1.88 pp (−3.96 to +0.21), and versus Jev −25.57 pp (−27.97 to −23.18). All returned valid choices. Temperature calibration reduced final Brier from .537 to .534. Calibration on public transfer is still worse than for the parent. See the latest 320 and earlier 1,600 sections of the score file for separate comparisons.

On new synthetic items the final model got 79/80 ordering, 80/80 causal, 47/80 negation and 80/80 binding. All four decisions were correct in only 1/20 negation groups. Both directions were correct on 140/160 comparisons versus 75/160 for Direct. Both wordings were correct on 126/160 versus 69/160. The causal template was already solved by the parent. This task tests role changes within familiar operations. The two names also change position, so a positional shortcut remains possible.

On additional texts, swapping in the new syntax alone dropped the verifier from 338 to 282 correct. Adapter training recovered 41, but adding the head lost 25 (−5.21 pp, paired interval −7.92 to −2.50). The head also lost 26 public decisions (−1.35 pp, −2.66 to −0.10). The final model changed answers across wordings on 77/240 texts versus 51/240 for the original verifier. These comparisons isolate the head at inference. They do not prove that more training data hurts or that the teacher caused the synthetic gain. Keep the existing default. Next isolate claim quality using held-out human rewrites, preserve a direct-choice control and compare the same adapter with and without a residual head before increasing scale.
