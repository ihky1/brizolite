# brizolite Ray Nova-14.3 · Knowledge Preservation

## Locked design

Seed 17. One bounded ihky1 H100 request, 155 seconds, no retries.
The confirmed zero spend cap applies. Reserve $0.248 against at least
$0.27 free after the updated Nova-14.2 charge ($0.12265095). The separate
TypeSafe API ceiling remains $1 across studies. Only public contexts,
questions and options go to Jev. No test labels or Jev answers go to Modal.

Primary endpoint is preservation of the 640 previous decisions versus
Nova-14.1 Single, equally weighted across eight tasks. A practical target
is at most two points of loss. Secondary endpoint is transfer to four new
public validation sets, 80 examples each. Report each panel separately,
paired differences with 5,000 within-task bootstrap draws, 95% intervals,
wins/losses, calibration, coverage and latency. Single, Combined and
Nova-14.2 distilled are rerun in the same process, each with its own
original input format. Jev 1.16 uses the same content and option order.
Reuse its cached answers for the two old panels. No selection by test score.

Update Single's rank-8 Q/V LoRA and decision head on Qwen3-0.6B,
without the Nova-14.2 correction layer. Use 1,536 [verified teacher
distributions](../checkpoints/ray-v14.2/teacher.json), 384 per candidate
count from two through five. Average the gold target and Qwen3-4B
probabilities. Sample recurring classes round-robin within a quota,
then weight their losses by normalized inverse square root frequency.
Free-text options retain unit weight. Penalize the highest-scoring
incorrect option under the frozen parent with 0.15 times softplus of
a 0.5 margin violation. Interleave 320 binary training items per old
skill (banking, BoolQ, entailment and science), half positive in each.
Use binary cross entropy on replay. The matched control drops only
0.8 times the temperature-scaled KL from parent to student (T=2)
on both replay and teacher examples. One epoch, 215 steps each.

[Manifest](../checkpoints/ray-v14.3/data.json) records split indices,
hashes, source revisions and license metadata. Training sources follow
[Nova-14.2](RAY_V142.md) and [Nova-14](RAY_V14.md). The generator
excludes exact encoded overlap with evaluation under Single. All new
examples are public benchmarks. No claim of unseen pretraining data.
WinoGrande XL tests blank completion, WiC word sense in context,
MRPC paraphrase recognition and OpenBookQA science questions without
extra facts. WiC and MRPC are stratified 40/40. All positions are
shuffled. Only examples fitting both formats below 192 tokens qualify.

## Reproduction

[Builder](../experiments/ray143_data.py) expects archived Nova-14 and
Nova-14.2 token caches, Qwen3-0.6B snapshot and four validation parquet
files named after the source keys in runs/ray143. Resolve each manifest
revision at its config/validation-00000-of-00001.parquet and check the
SHA256. Local JSON with original cases stays outside Git. For scoring
also retain runs/ray141 and runs/ray142 external panels. Use the stored
[Jev results](../checkpoints/ray-v14.3/jev.json) and run
experiments.ray143_eval to verify hashes and rescore without an API.
All three panels use explicit choice options, including Yes/No pairs.
This differs from asking the standalone binary head for a probability.

The experiment exports complete Single-compatible adapters. Only one
is needed at inference. No teacher or correction module is loaded.

```python
from experiments.ray143_predict import Decision
ray = Decision()
weights = ray("The parcel arrived broken.", "Which issue is reported?",
              ["Late arrival", "Damage", "Wrong item"])
```

## Results

[Scores](../checkpoints/ray-v14.3/summary.json) · [Runtime](../checkpoints/ray-v14.3/training.json) · [Adapters](../checkpoints/ray-v14.3/)

All 960 decisions scored per system. Columns show counts on the two
old panels, their equal-weight mean and the new panel.

| System | 14.1 /320 | 14.2 /320 | Retention | New /320 | New Brier ↓ |
|---|---:|---:|---:|---:|---:|
| Nova-14.1 Single | 232 | 197 | 67.03% | 154 | .685 |
| Nova-14.1 Combined | 227 | 173 | 62.50% | 153 | .741 |
| Nova-14.2 distilled | 195 | 200 | 61.72% | 161 | .716 |
| Nova-14.3 without KL | 238 | 197 | 67.97% | 155 | .635 |
| Nova-14.3 | 234 | 199 | 67.66% | 155 | .652 |
| Jev 1.16 | 302 | 270 | 89.38% | 268 | .247 |

The predeclared retention target was met. Against Single, Nova-14.3
fixed 25 and broke 21, +0.63 pp (95% interval −1.41 to +2.66).
Against Nova-14.2 it gained 5.94 pp (+2.19 to +9.53). Versus the
matched no-KL control it lost 0.31 pp (−1.88 to +1.25). The results
do not establish a benefit from KL. Replay, negative mining, class
balancing and LoRA were changed together versus older versions.
Single scored 197 here versus 195 in the 14.2 run. The GPU and batching
changed. The cause was not isolated. Use the matched measurements.

| New task /80 | Single | Combined | 14.2 | No KL | 14.3 | Jev |
|---|---:|---:|---:|---:|---:|---:|
| WinoGrande | 40 | 43 | 41 | 38 | 40 | 73 |
| WiC | 40 | 39 | 44 | 44 | 41 | 58 |
| MRPC | 42 | 41 | 43 | 41 | 41 | 60 |
| OpenBookQA | 32 | 30 | 33 | 32 | 33 | 77 |

On new tasks Nova-14.3 reached 48.44% versus uniform 43.75%.
It gained 0.31 pp over Single (−1.88 to +2.50), lost 1.88 pp
to Nova-14.2 (−6.25 to +2.50) and trailed Jev by 35.31 pp
(−41.88 to −28.75). It averaged 69.82% confidence. Eight tasks
in retention and four new ones, one training seed. Intervals describe
sampling variation within these tasks. No evidence of broader transfer.

## Runtime

NVIDIA H100 80 GB. 596,049,920 base plus 1,278,209 trainable adapter
and head parameters, 597,328,129 total. Training took 22.25 s with
KL and 23.14 s without, 65.72 s across the measured process. Peak
allocated GPU memory was 12.38 GB. On two-option WinoGrande inputs,
five warmups then 20 samples, GPU p50/p95 26.54/28.68 ms per decision
including transfer, excluding tokenization. Jev network p50/p95
204.01/255.28 ms across the 320 requests is not hardware matched.
[TypeSafe pricing](https://docs.typesafe.ai/models.md) implies about
$0.0024 for 112,469 recorded input tokens. Modal app
ap-4Sn3BLAlMZziXlFhuEdRIp used $0.09601920 in reported credits,
billed $0. Output hashes verified and CPU smoke check passed with
both candidate orders.

## Post hoc format diagnostic

With 40 Yes and 40 No labels per task, the GPU choice path predicted
Yes 77 times on WiC and 73 on MRPC. [CPU rerun](../checkpoints/ray-v14.3/diagnostic.json)
uses identical weights and question text, comparing explicit choices
against the existing standalone binary interface. CPU choice scored
41/80 on each, predicting Yes 77 and 75 times. The binary path scored
41/80 on WiC (71 Yes) and 50/80 on MRPC (50 Yes). The two extra CPU
Yes predictions reflect an unmatched device, precision and batch setup.
The binary improvement is specific to paraphrases in this sample.
This diagnostic does not change primary scores. A next test should
train on aligned binary and explicit-choice views of the same examples
and evaluate both paths on untouched, polarity-balanced tasks.
