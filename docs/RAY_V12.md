# brizolite Ray Nova-12 · Foundation Transfer

Locked plan. Nova starts at Qwen3-0.6B, the standard post-trained
checkpoint, not the separate Base release. Baseline means prior to any
brizolite training. Model revision c1899de289a04d12100db370d81485cdf75e47ca,
Apache 2.0. No Prism weights, prior Ray model, Jev labels or teacher
predictions. Seed 17. Last confirmed free credit floor after usage
about $0.56 with zero spend cap. One H100 job, 320 seconds maximum,
no retries, estimated ceiling $0.52 including transfers.

Primary endpoint repeats 160 complete squares on 640 known prompts
from Core-11, comparing Core-11.1 Complete and cached Jev 1.16.
Report all three single-seed comparisons versus Qwen before training.
Secondary endpoints are individual decisions, paired correctness,
calibration, the five-panel macro, latency, memory and retention.
Use the same candidate pools and scorers. Evaluation labels stay local.
The benchmark informed prior data design. It is not a blind test.

Fixed 12288 labeled rows, 6144 synthetic rows from the Core-11.1
generator, 4096 SNLI train pairs after skipping 310000 valid labels,
2048 BoolQ train rows excluding prior calibration passages. No exact
train/test pair overlap. See [training sources](RAY_V11.md) and
[Core-11.1](RAY_V111.md). One pass, 96 length-bucketed batches of 128,
fixed order per arm. Yes minus No projection is the baseline. All arms
learn the same scalar projection and bias. Frozen updates only that
head, LoRA adds rank 8 scaled by 2 on query and value projections in
blocks 27–28, Partial updates those entire blocks. All arms start from
the same initial model. Cache post-block-26 states to share computation.

## Reproduction

Use the [official checkpoint](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)
in runs/ray12/base. Download config.json, generation_config.json,
tokenizer.json, tokenizer_config.json and model.safetensors at that
revision. The launcher packages those files separately from the training
and evaluation input tokens. Training checks the SHA256 in
[ray12_data.py](../experiments/ray12_data.py). Base weights stay out of Git.

With prior local datasets available, run the following in their respective
project and Modal environments. Budget and a confirmed zero cap are
required for the remote step. A completed run does not need another job.

```sh
python -m experiments.ray12_data
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray12
cp runs/ray12/verified/* checkpoints/ray-v12/
python -m experiments.ray12_eval
```

For offline batched inference from the repository root, use the same
base snapshot with the selected arm's delta files.

```python
from experiments.ray_v12 import predict
p = predict([("The store is closed.", "Is the store open?")], arm="lora")
```

## Input contract

Use the native chat template with thinking disabled and a single user
turn. Ask for Yes or No only, followed by question and context. Score
the final prompt position in one causal pass. The decision projection
starts at the difference of the Yes and No output vectors with zero
bias. The sigmoid probability normalizes just those two alternatives.
This is not a calibrated probability across the full vocabulary.
No generation, chain of thought, test-time search or rule parser.

Preserve the assistant suffix when clipping the input to 192 tokens.
[Data manifest](../checkpoints/ray-v12/data.json) counts rows reaching
the cap including 2928/3000 SciFact candidates and 875/3270 BoolQ
questions. No 640-panel example reaches it. Right padding cannot affect
earlier positions under causal attention. The tests check native and
split logits, padding, trainable parameter boundaries and scorer behavior.
The first four real FP32 examples differed from native logits by less
than 0.00004 before training. Cached GPU computation uses BF16 with
FP32 optimizer parameters. Partial uses FP32 residuals in its two updated
blocks. Numerical equivalence across precision modes is not assumed.

Core-11.1 uses separate ranking and action heads. Nova ranks all
candidates using the same binary logit. Compare whole systems. RTE,
COPA, BoolQ, SciFact nDCG@10 and Alchemy each contribute one fifth
of the secondary index. The 640 primary decisions are eight synthetic
templates in four languages, 20 scenarios per template. A complete
scenario requires all four answers. Chance is 6.25% under independent
fair guesses. Constant answers score zero complete and 50% individually.
Reported 95% intervals resample eight templates for complete accuracy,
or matched rows within each task for the five-panel index, 5000 draws.
They cannot capture seed variance. No independent Jev result is
available on the five-panel index. Other legacy rule and advice routes
are unmeasured under this new decision contract.

## Results

[Matched scores and intervals](../checkpoints/ray-v12/summary.json) ·
[Training and timing](../checkpoints/ray-v12/training.json) ·
[Checkpoint digests](../checkpoints/ray-v12/checksums.json)

| System | Correct /640 | Complete /160 | Both facts /320 | Both questions /320 | Brier |
|---|---:|---:|---:|---:|---:|
| Jev 1.16 | 640 | 160 | 320 | 320 | .003 |
| Core-11.1 Complete | 304 | 11 | 102 | 51 | .351 |
| Qwen before training | 320 | 0 | 0 | 0 | .402 |
| Frozen + head | 320 | 0 | 0 | 20 | .310 |
| LoRA | 324 | 0 | 4 | 23 | .293 |
| Partial | 335 | 0 | 16 | 26 | .280 |

[Directional analysis](../checkpoints/ray-v12/direction.json) from
experiments.ray12_direction. Before training, all transfer, RTE and BoolQ
logits were positive. Frozen, LoRA and Partial predicted yes on 40, 42
and 115 transfer rows respectively. Even a different threshold per
scenario could recover only one Partial square. This upper bound requires
both positives to outrank both negatives. Partial ranks the higher-scoring
fact correctly 47.19% of the time with ties weighted one half.

| Panel | Core-11.1 | Qwen | Frozen | LoRA | Partial |
|---|---:|---:|---:|---:|---:|
| RTE 277 | 50.90 | 52.71 | 55.96 | 55.60 | 54.51 |
| COPA 100 | 56 | 72 | 74 | 72 | 71 |
| BoolQ 3270 | 64.89 | 62.17 | 45.72 | 47.09 | 48.65 |
| SciFact 300 | 59.22 | 44.82 | 45.46 | 45.96 | 45.93 |
| Alchemy 899 | 47.27 | 4.00 | 3.45 | 3.78 | 4.12 |
| Macro | 55.66 | 47.14 | 44.92 | 44.89 | 44.84 |

There were no missing valid actions across 23563 candidates. Partial
versus Core is −10.82 pp [−13.95, −7.76]. Partial versus Qwen
is −2.30 pp [−4.62, −0.01]. The near tie among trained models is not
a basis for promotion. The order of the examples, one seed and small
budget matter. A generic yes/no question about a candidate action is
particularly weak compared with a dedicated head. This experiment
cannot determine the effect of parameter count alone.

## Verification and cost

[CPU audit](../checkpoints/ray-v12/audit.json) from experiments.ray12_audit
used one square from each template (32 rows). The unmodified FP32
language model's highest-probability next token was Yes in all 32 cases.
Moving the question after the context also gave 32 Yes decisions.
Maximum native versus split FP32 logit gap was 0.00003946. Local FP32
reloads agreed with the H100 mixed-precision verdicts on 32/32 rows
for Base, Frozen and LoRA and 26/32 for Partial. This unresolved
cross-device discrepancy limits reproducibility of the Partial arm.
Reported metrics use the original H100 scores throughout.

The native model has 596049920 parameters. The decision path has
596050945 including the scalar head, with 81920 additional LoRA
parameters in that arm. One H100 80 GB. Peak PyTorch allocation
13.73 GB. Total experiment time inside the worker 47.51 s, including
26.05 s setup and shared forward cache. The marginal optimization times
below exclude that cache. All-in metered cost about $0.073 covered by
credits. Local setup, upload and download are separate.

| Arm | Trainable | Updates | Training s | Single p50/p95 ms | Eight p50/p95 ms |
|---|---:|---:|---:|---:|---:|
| Qwen | 0 | 0 | — | 27.69 / 28.83 | 27.58 / 39.91 |
| Frozen | 1025 | 96 | 0.73 | 27.78 / 28.17 | 27.63 / 28.35 |
| LoRA | 82945 | 96 | 1.50 | 28.23 / 29.75 | 27.86 / 28.59 |
| Partial | 31462913 | 96 | 1.52 | 27.98 / 29.60 | 27.85 / 29.29 |

Eight warm-up batches then 32 timed batches per size, pretokenized
transfer inputs including tensor construction, host transfer and the
full uncached forward pass. No comparison to remote API latency or
prior Mac CPU timings. Cold start and RSS were not measured.

Next diagnostic: use matched two-candidate training and counterbalanced
label verbalizations, then test on fresh domains. Keep Nova experimental.
