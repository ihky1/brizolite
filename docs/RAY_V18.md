# brizolite Ray Pulsar-18 · Native Decision Architecture

## Frozen protocol

The primary outcome for each single-pass noncausal arm is macro Choice accuracy across six transfer families versus the rerun Nova-17. Evaluate unmodified KnowLine separately. Both start from their original 4B weights. The previous adapters serve only as controls. Secondary comparisons use the new weights with causal attention once and twice, 640 retained cases and the same ten S1MB tasks. Jev 1.13 is an archived aggregate on those ten tasks only. No Jev supervision or API calls.

- One job on ihky1, two H100-class GPUs, no retries, 6,000 seconds maximum, reserve $19 from the $30 confirmation less $1.015 metered since, zero spend cap. Seed 18 for both arms. One epoch, one optimizer update per length bucket, same shuffle. BF16 backbones with rank-8 float32 LoRA (scale 2) on query and value in all eight full-attention layers. AdamW 0.00004 for adapters and 0.0003 for the head, gradient norm clipped at 1.
- Each batch randomly uses causal or bidirectional full attention. The 24 linear recurrent layers remain causal. A shared normalized 256-unit GELU projection and three residual outputs add to the pretrained letter readout. Use cross-entropy plus Noul Brier and normalized Score error. Fit temperatures separately on 512 calibration inputs per mode. No teacher targets.
- Each arm gets 16,384 text decisions from [17.1](RAY_V171.md) and 4,096 generated policies with 20 records and three labels per record (lane, eligibility, rank). This is 262,144 supervised decisions over 20,480 input sequences. Shared prompts and correlated labels limit diversity. Policy rows are evaluated at their own final token. Labels stay outside the prompt. The generator samples six domains and new mappings. Research use only given mixed licenses including SciQ CC BY-NC.
- Four generated families use seed 1807 and 60 triples each. Score the original, a paraphrase and a fact intervention together. Two more families use 120 remaining validation examples each from RTE and SWAG, seed 1818, excluding the previous contexts. These two test new records from familiar sources. They are not guaranteed unseen in pretraining. Equal family weight, paired 5,000-draw stratified bootstrap by scenario or individual public example, conditional on this seed. Evaluation targets stay local.

[Generator](../experiments/ray18_data.py) · [Data hashes](../checkpoints/ray-v18/data.json) · [Training sources](../checkpoints/ray-v17.1/data.json) · [Base revisions](../checkpoints/ray-v18/models.json) · [Training](../experiments/ray_v18.py) · [Launcher](../experiments/modal_ray18.py)

## Outcome

Keep the controls. Both single-pass models missed their respective parent results on the new families. The Qwen arm reached 62.22% versus 64.81% for Nova-17, a difference of −2.59 percentage points (paired 95% interval −4.95 to −0.28). The KnowLine arm reached 79.58%, up 14.77 points against Nova-17 (+11.99 to +17.59), but down 1.85 against its original KnowLine control (−3.89 to +0.19). The starting checkpoint accounts for most of the gap between the arms.

A secondary result is worth retaining. Qwen with repeated input gained 6.17 points on S1MB Choice (+3.00 to +9.33), including 15 more correct answers on BoardGameQA and nine more on Temporal NLI. Its independent macro gain was only 0.37 points (−1.53 to +2.27) and average RTE/SWAG accuracy was unchanged. This is evidence of a benchmark gain with uncertain transfer. Repeating the input on the trained KnowLine arm cost 2.18 points versus untouched KnowLine (−3.66 to −0.79). At one read, switching from causal to noncausal attention helped the KnowLine arm by 2.45 points (+0.51 to +4.44) and the Qwen arm by 0.37 (−1.81 to +2.45).

[Metrics and paired intervals](../checkpoints/ray-v18/metrics.json) · [Qwen predictions](../checkpoints/ray-v18/base-predictions.json) · [KnowLine predictions](../checkpoints/ray-v18/know-predictions.json) · [Checksums](../checkpoints/ray-v18/checksums.json)

### Transfer

All 2,600 evaluation inputs were scored by every arm. Uniform chance on the 960 transfer inputs is 29.17% by family, and a per-family majority position gives 34.77%. Each of the four synthetic families contributes 180 requests. RTE and SWAG have 120 each. Rows below show percentages. The two rows without a mode are the original controls.

| Model | Macro | Keys | Trains | Ukrainian | Stock | RTE | SWAG |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nova-17 | 64.81 | 72.78 | 18.89 | 100.00 | 30.56 | 93.33 | 73.33 |
| Qwen · causal | 61.85 | 67.78 | 23.89 | 83.89 | 28.89 | 92.50 | 74.17 |
| Qwen · noncausal | 62.22 | 66.67 | 27.22 | 90.00 | 24.44 | 91.67 | 73.33 |
| Qwen · twice | 65.19 | 66.67 | 24.44 | 100.00 | 33.33 | 92.50 | 74.17 |
| KnowLine Gen5.5 | 81.44 | 66.67 | 61.67 | 100.00 | 82.78 | 94.17 | 83.33 |
| KnowLine · causal | 77.13 | 66.67 | 66.67 | 100.00 | 56.11 | 92.50 | 80.83 |
| KnowLine · noncausal | 79.58 | 65.00 | 70.00 | 100.00 | 63.33 | 94.17 | 85.00 |
| KnowLine · twice | 79.26 | 54.44 | 62.22 | 100.00 | 82.22 | 93.33 | 83.33 |

### Robustness

Rates in percent over 240 triples. The rephrasing in the key task adds a reference-resolution step. KnowLine scored 60/60 when asked for the final green key holder and 0/60 when asked who ends up with the key held by the initial owner. In the first scenario Ben starts with green, swaps with Finn and receives green back. KnowLine chose Ben for the direct question and Amir for the indirect question. This template always returns the object to its original owner in the first two views. Swapping names alone does not establish a general capability. Use varied endpoints and independently written paraphrases in the next study. The Ukrainian task also saturates for most arms and covers one narrow policy pattern.

| Model | All three | Both phrasings | Both facts | Wording flip ↓ |
|---|---:|---:|---:|---:|
| Nova-17 | 29.58 | 31.25 | 51.25 | 46.67 |
| Qwen · causal | 17.50 | 29.17 | 43.75 | 47.08 |
| Qwen · noncausal | 19.17 | 25.42 | 45.00 | 53.33 |
| Qwen · twice | 25.00 | 31.67 | 50.42 | 49.58 |
| KnowLine Gen5.5 | 46.25 | 60.00 | 75.00 | 34.17 |
| KnowLine · causal | 40.42 | 57.92 | 66.25 | 31.25 |
| KnowLine · noncausal | 42.08 | 59.17 | 66.67 | 30.83 |
| KnowLine · twice | 43.33 | 63.75 | 62.92 | 28.33 |

### Ten shared S1MB tasks and 640 retained requests

Choice accuracy (600) and retention are percentages. Noul Brier (200), normalized expected Score MAE (200), ten-bin Choice ECE and transfer ECE are errors. Transfer ECE pools requests. Jev lacks matched transfer and retention measurements.

| Model | Choice ↑ | Noul ↓ | Score ↓ | Retention ↑ | Choice ECE ↓ | Transfer ECE ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Nova-17 | 65.00 | 0.1936 | 0.1015 | 83.59 | 0.1495 | 0.1217 |
| Qwen · causal | 61.67 | 0.2258 | 0.1312 | 82.19 | 0.1248 | 0.0728 |
| Qwen · noncausal | 66.83 | 0.2297 | 0.1218 | 81.88 | 0.1067 | 0.0970 |
| Qwen · twice | 71.17 | 0.1851 | 0.1030 | 83.44 | 0.0691 | 0.1049 |
| KnowLine Gen5.5 | 91.83 | 0.1390 | 0.0811 | 87.97 | 0.0216 | 0.0488 |
| KnowLine · causal | 91.83 | 0.1378 | 0.1132 | 85.16 | 0.0144 | 0.1056 |
| KnowLine · noncausal | 91.33 | 0.1409 | 0.1048 | 87.50 | 0.0186 | 0.0728 |
| KnowLine · twice | 91.00 | 0.1379 | 0.0870 | 87.34 | 0.0368 | 0.1001 |
| Jev 1.13 public | 74.83 | .1317 | .0763 | — | — | — |

### Resources

[One completed job](https://modal.com/apps/ihky1/main/ap-Z7jJW5oo8a0fTAe446tBgw) used [$1.54 in credits](../checkpoints/ray-v18/usage.json), $0 billed. Wall time was 591 seconds. Each arm ran on a separate H100 80 GB in parallel, with 1,117 updates and 34.74 GiB peak training allocation. Qwen trained for 372.75 s and KnowLine for 373.00 s. Each had 4,539,265,536 frozen and 1,585,950 trainable parameters (917,504 LoRA plus 668,446 head), 4,540,851,486 total. Nova-17 has 4,539,933,982 parameters and untouched KnowLine has 4,539,265,536, both fully frozen.

[Qwen weights](../checkpoints/ray-v18/base.safetensors) · [KnowLine weights](../checkpoints/ray-v18/know.safetensors) · [Qwen timing](../checkpoints/ray-v18/base-training.json) · [KnowLine timing](../checkpoints/ray-v18/know-training.json)

Four warmups and 40 matched single S1MB requests from prepared token IDs through selection, including tensor construction. Excludes tokenization, network and temperature scaling. Cold start, eight-request latency, CPU performance and Jev latency unmeasured.

| Model | p50 ms | p95 ms | Peak GiB |
|---|---:|---:|---:|
| Nova-17 | 70.34 | 106.47 | 8.87 |
| Qwen · causal | 54.60 | 69.85 | 8.77 |
| Qwen · noncausal | 61.81 | 74.95 | 8.78 |
| Qwen · twice | 61.37 | 91.76 | 8.91 |
| KnowLine Gen5.5 | 67.04 | 101.13 | 8.87 |
| KnowLine · causal | 51.66 | 66.06 | 8.77 |
| KnowLine · noncausal | 62.04 | 75.28 | 8.78 |
| KnowLine · twice | 61.12 | 86.30 | 8.91 |

## Reproduction and interpretation

Start with the exact source cache from [Nova-17.1](RAY_V171.md), including its tokens.zip, the [Nova-17](RAY_V17.md) base tokenizer, prior head and S1MB sources. Use the RTE and SWAG validation files recorded in data.json. Run `python -m experiments.ray18_data` in an isolated copy. The launcher expects fresh local and volume destinations, two GPUs, a separately checked credits budget and a zero cap. Copy verified files from the returned seed18 directory before `python -m experiments.ray18_eval`. The [scorer](../experiments/ray18_eval.py) verifies the original evaluation digest and returned file hashes. The noncausal attention mask follows the single-question approach in the [Flash protocol](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3). No Flash weights or predictions are used. Single-decision text formatting and attribution follow [Nova-17](RAY_V17.md#serving-code-notice).

The [research loader](../experiments/ray18_predict.py) requires Transformers 5.17 and a full local copy of the exact parent. Use `arm="base"` with Qwen3.5-4B, or `arm="know"` with KnowLine-4B-Gen5.5. Pass `mode="causal"`, `"noncausal"` or `"twice"`. Only the latter repeats the request and uses causal attention. Choice returns a zero-based index, Noul takes yes then no descriptions and Score expects ascending equally spaced levels. Experimental single-request text inference excludes image, long-context and multi-question guarantees. CLI and Inspector defaults are unchanged.

```python
from experiments.ray18_predict import load

decide = load("/path/to/KnowLine-4B-Gen5.5", arm="know", device="cuda", mode="twice")
decision = decide("choice", "Card declined during checkout.", "Route this ticket.", ["Payments", "Delivery"])
```

The two controls use causal repeated prompts. Comparing them with the repeated trained arms matches the reading mode. The Nova-17 control has its published residual head and temperatures. The KnowLine control uses the local BF16 letter scorer with unit temperature. Causal versus noncausal at one read changes the attention mask at inference while holding each trained checkpoint fixed. Effects of mixed-mask training, corpus composition, deep adapters and residual head training are confounded. Comparisons among trained arms are secondary. The public Jev comparison uses [archived S1MB aggregates](https://huggingface.co/datasets/hotchpotch/s1mb-result/tree/f30d776d891811c555a5546fb96acc3d791a7826) with a different serving stack. See the [exposure audit](RAY_V171.md#knowline-beyond-the-ten-task-slice) for KnowLine.
