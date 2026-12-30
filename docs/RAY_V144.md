# brizolite Ray Nova-14.4 · Unified Decision Representation

## Frozen protocol

One seed 17. One bounded H100 job on ihky1, 94 seconds, zero retries,
zero spend cap. Reserve $0.151 against the conservative $0.17 free
floor after Nova-14.3. Separate TypeSafe ceiling $1 across studies.
No training or model selection on Jev. Only public examples and choices
go to the API. No evaluation answers or Jev outputs go to Modal.

Primary endpoint is macro top-one accuracy on 320 fresh validation
examples from the four [Nova-14.3 sources](RAY_V143.md) versus that
version and unmodified Qwen3-0.6B using the same two
choice orders. Evaluate 80 per dataset, stratified 40/40 on WiC and
MRPC. Exclude prior exact normalized contexts. These are new examples
of known task types. The other 960 examples measure historical progress
on the same 12 tasks. Report 5,000 paired within-task bootstrap draws
and task-resampled sensitivity, paired correctness under reversal,
calibration, coverage, retention and latency. Single run, no tuning.
The 320 fresh examples overlap the old panel in task mix, so keep
these endpoints separate. Pretraining exposure is unknown.

Use the original standard post-trained Qwen3-0.6B snapshot from Nova-12
(c1899de289a04d12100db370d81485cdf75e47ca, Apache 2.0), thinking off.
Compare greedy first-token generation (invalid tokens count as errors),
a restricted first-token readout over valid option letters and the old
Yes minus No verifier. Extend the binary Nova-12 and 12.1 LoRA models
to choice by the identical candidate-verification wrapper as Nova-14.3.
This is a common adaptation, not a native choice capability at release.
Remap the last two Nova-12 LoRA blocks to layers 26 and 27. Use original
readouts for each model. Also test the Nova-14.3 adapter with the original
LM letter projection instead of its learned head. No free-form reasoning
or chain-of-thought benchmark. New and cached Jev 1.16 Choice results
are compared on the same content and ordering as the first pass.

Start fresh rank-8 Q/V LoRA on the unmodified Qwen snapshot. Both binary
and multiple choice use one letter projection. Train 1,024 selected
Nova-14.3 teacher examples (equal counts by width, half gold and half
Qwen3-4B probabilities) plus 768 balanced binary replay examples from
four prior skills. Shuffle options. Rephrase the instruction and reverse
the options for a second view. Align probabilities and add half the
squared probability distance to mean cross entropy. One epoch, 112 updates.
At inference average the realigned logits of two orders with identical
instructions. This costs two sequences per decision, batched together.
Report single-order scores too. Semantic questions are not rewritten.
The contract supports two to six choices within 320 tokens.

[Training sources](RAY_V143.md) · [Indices and hashes](../checkpoints/ray-v14.4/data.json)

## Progress on the same inputs

[Scores and uncertainty](../checkpoints/ray-v14.4/summary.json) · [Weights](../checkpoints/ray-v14.4/unified.safetensors) · [Runtime](../checkpoints/ray-v14.4/training.json)

| System | History /960 | Accuracy | Fresh /320 | Accuracy |
|---|---:|---:|---:|---:|
| Unmodified Qwen, candidate verifier | 456 | 47.50% | 138 | 43.13% |
| Nova-12 LoRA | 447 | 46.56% | 138 | 43.13% |
| Nova-12.1 LoRA | 559 | 58.23% | 136 | 42.50% |
| Nova-14.3 | 585 | 60.94% | 142 | 44.38% |
| Unmodified Qwen, letters | 600 | 62.50% | 149 | 46.56% |
| Nova-14.3 adapter, letters | 637 | 66.35% | 167 | 52.19% |
| Nova-14.4 | 629 | 65.52% | 174 | 54.38% |
| Jev 1.16 | 840 | 87.50% | 268 | 83.75% |

All rows above returned valid choices on every input. History contains
12 equally weighted tasks. Fresh contains four, so only compare models
within columns. Prior studies influenced the design. These are not 16
independent domains. On the first four historical tasks alone Nova-14.4
scored 169/320 versus 154 for Nova-14.3. On the remaining eight it scored
460/640 versus 431. Earlier published counts may differ slightly with
GPU batching, precision and order. The table uses the matched rerun.

On history the increment over Nova-12 is 18.96 pp (95% interval +15.10
to +22.81). Against 12.1 it shrinks to 7.29 pp. Against 14.3 it is
4.58 pp (+0.63 to +8.44), winning eight tasks and losing four. When
resampling whole tasks the latter interval spans −2.71 to +11.35.
On fresh examples the increment over 14.3 is 10.00 pp (+1.56 to +18.75)
and over Qwen with the same letter scoring 7.81 pp (+2.50 to +12.81).
Jev leads by 29.38 pp. The four fresh task counts are:

| /80 | Qwen letters | 14.3 | 14.3 letters | 14.4 | Jev |
|---|---:|---:|---:|---:|---:|
| WinoGrande | 39 | 40 | 46 | 40 | 75 |
| WiC | 40 | 36 | 39 | 42 | 62 |
| MRPC | 35 | 41 | 42 | 52 | 57 |
| OpenBookQA | 35 | 25 | 40 | 40 | 74 |

The strongest control changes only how the Nova-14.3 adapter is queried
and read out. Against this control the 14.4 difference is −0.83 pp
on history and +2.19 pp on fresh (−5.31 to +10.00). Prompt format,
candidate visibility and projection change together. Evidence for
better weights alone is weak. Results support improving the interface
before attributing losses to model capacity.

## Format, calibration and limitations

Qwen's unconstrained greedy first token was outside the exact allowed
letter IDs on 220/320 fresh and 561/960 historical prompts. With these
counted as errors it scored 43 and 250 respectively. This strict test
does not measure longer generations, whitespace-tolerant parsing or
reasoning. The restricted two-order baseline is the meaningful control.

On the first order alone Qwen scored 146/320 and 534/960. Nova-14.4
scored 161 and 614. Reversing the list changed the single-pass choice
on 261/320 fresh inputs for Qwen versus 127 for Nova-14.4. Both orders
were correct on 38 versus 105. Averaging guarantees reversal symmetry
up to ties, not invariance to all permutations. Fresh Brier dropped
from .614 to .529 (Jev .234). On WiC, 14.4 selected Yes only twice
with 40 positive labels. On MRPC it selected Yes 28 times. Bias changed
direction and remains severe. No CLI promotion.

An [exploratory average](../checkpoints/ray-v14.4/probe.json) of the
two letter adapters after seeing the results reached 644/960 but only
168/320. This doubles the sequence cost and does not justify deployment.
Next isolate class bias with balanced minimal pairs, semantic label
aliases and fixed order controls. Evaluate on new domains and repeat
across seeds before another architecture change.

## Runtime and reproduction

NVIDIA H100 80 GB, 596,049,920 base plus 1,146,880 trainable parameters
(597,196,800 total). Training 15.05 s, measured process 33.34 s, peak
allocation 14.26 GB. First 25 two-option WinoGrande decisions, five
warmups and 20 measurements on tokenized inputs, both orders batched.
Nova-14.4 p50/p95 29.73/30.04 ms versus Qwen 26.50/42.02 ms. Timing
includes GPU transfers and decision scoring. Legacy latency unmeasured.
Jev network p50/p95 205.08/263.33 ms over 320 calls, not comparable.
[API pricing](https://docs.typesafe.ai/models.md) implies about $0.0024
for 112,404 input tokens. Modal app ap-H94eAnRv2YqRRlyTmu1583 used
$0.06030360 in reported credits and billed $0.

Use experiments.ray144_data with the archived local Nova-14.1–14.3
panels, Nova-14.3 validation parquet files, Nova-14.2 and 14.3 token
caches and original Qwen snapshot. The scorer experiments.ray144_eval
verifies the downloaded hashes and Jev digests without new API calls.
The exploratory analysis is experiments.ray144_probe. For local inference:

```python
from experiments.ray144_predict import Decision
ray = Decision()
ray("The parcel arrived broken.", "Was the parcel damaged?")
```

A CPU smoke test matched explicit No/Yes and Yes/No probability maps.
