# brizolite Ray Nova-14.5 · Bias-Free Decision Learning

## Locked design

One H100, ihky1, 60 seconds maximum, zero retries, confirmed zero spend cap.
Reserve $0.096 against at least $0.109 remaining after the reported
$0.06030360 for Nova-14.4. Separate $1 TypeSafe ceiling across studies.
Send only public context and choices to Jev. No Jev supervision or test
answers sent to Modal. Seed 17. Start at the saved [Nova-14.4](RAY_V144.md)
Qwen3-0.6B LoRA adapter. No change to inference size.

Primary outcome is macro accuracy on 320 more examples from the
[Nova-14.3 validation sources](RAY_V143.md) versus Nova-14.4, original
Qwen3-0.6B and live Jev 1.16 Choice. Each task contributes 80 examples.
Exclude matching normalized context strings from the preceding 1,280.
WiC and MRPC have 40 positives each. These are known task types.
Preservation uses the four archived 320-item panels. Distinguish the
repeated four-task panel from the 960 twelve-task history. Use matched
inputs, archived predictions when indicated, paired 5,000 within-task
resamples and Brier scores. No tuning on evaluation labels.

Primary inference averages forward and reversed letter logits after
subtracting 0.5 times the corresponding empty-context logits. The question
and options remain unchanged. Compare one sequence, two orders, one
order with a blank reference, and all four sequences. A true one-pass
candidate uses one sequence without the blank reference. Require no
more than two percentage points loss on both fresh and pooled prior
examples to consider replacing full inference. Report tendency to say
Yes per task, both-order correctness and reversal disagreements before
averaging. The experiment title states a goal, not an assurance of fairness.

[Builder](../experiments/ray145_data.py) uses the archived Nova-14.3
training cache and Nova-14.2 teacher distributions. Enumerate all 2!,
3! and 4! permutations in selected groups, randomizing letter identifiers
in half the groups in expectation. Rotate four binary label pairs.
192 generated pairs swap a responsible person or change a paraphrase's
agent. Each includes one positive and one negative, both orders. Add a
margin loss on the change in aligned Yes/No log odds. Interleave 256
balanced replay items (32 per class per old skill) plus 176 decisions
with equal gold and teacher weight. 2,240 encoded rows, 75 updates.
[Indices and digests](../checkpoints/ray-v14.5/data.json) cover the pack.
No exact train/eval token matches. Joint training changes are not
individually ablated. Only the inference changes can be isolated here.

## Results

[Scores](../checkpoints/ray-v14.5/summary.json) · [Jev](../checkpoints/ray-v14.5/jev.json) · [Weights](../checkpoints/ray-v14.5/balanced.safetensors) · [Runtime](../checkpoints/ray-v14.5/training.json)

All models scored all inputs. First four task columns are counts out
of 80. The last column pools 1,280 old questions, including a second
sample of the four tasks. The pool therefore weights these tasks twice.

| System | WinoGrande | WiC | MRPC | OpenBookQA | Fresh | Earlier |
|---|---:|---:|---:|---:|---:|---:|
| Unmodified Qwen3-0.6B | 44 | 40 | 45 | 33 | 50.63% | 58.52% |
| Nova-14.4 | 42 | 40 | 43 | 46 | 53.44% | 62.73% |
| Nova-14.5 single order | 43 | 40 | 42 | 40 | 51.56% | 61.17% |
| Nova-14.5 both orders | 42 | 40 | 42 | 47 | 53.44% | 63.36% |
| Nova-14.5 both + reference | 46 | 42 | 44 | 45 | 55.31% | 63.98% |
| Jev 1.16 | 74 | 55 | 59 | 75 | 82.19% | 86.56% |

The full variant won 25 and lost 19 versus Nova-14.4, +1.88 pp
(95% interval −2.19 to +5.94). The older panels yielded +1.25 pp
(−0.78 to +3.28). Versus Qwen on fresh examples +4.69 pp
(−1.56 to +10.94), versus Jev −26.88 pp (−33.44 to −20.00).
No clear general accuracy gain. One training seed and four familiar
task types limit interpretation. Brier worsened from .519 to .535 on
fresh examples despite six more correct answers. Accuracy held flat
under matched two-order inference. Adding a blank reference to Nova-14.4
alone reduced its fresh count to 165. The benefit is not universal.

### What changed

Reversing the list changed the selected answer in 134/320 cases for
Nova-14.4 versus 104 after training and 95 after calibration. Both
orders were correct on 110, 124 and 129 respectively. This compares
individual orders before averaging. A single order lost 3.75 pp on
fresh inputs and 2.81 pp on old inputs versus the full method. It
missed the two-point criterion. A single order plus reference requires
two sequences and got 162/320.

Balanced WiC and MRPC contain 40 Yes labels each. Full inference produced
8 and 6 Yes decisions, respectively. Nova-14.4 produced 0 and 19.
The [post hoc ranking check](../checkpoints/ray-v14.5/diagnostic.json)
finds ROC AUC .649 and .670 for the full model versus .769 and .808
for Jev. In each task a random positive often outranks a random negative
even though both fall below the decision threshold. This suggests testing
a threshold learned on separate calibration domains while preserving
unseen tasks for verification. No thresholds were fit here.

### Runtime and reproduction

Qwen3-0.6B snapshot c1899de289a04d12100db370d81485cdf75e47ca,
596,049,920 base plus 1,146,880 trainable parameters. NVIDIA H100
80 GB. Training 8.37 s, measured process 18.69 s, peak allocation
12.58 GB. On the first 25 WinoGrande decisions, five warmups then 20
measurements, p50/p95 milliseconds were 28.98/40.97 for one sequence,
28.78/42.35 for two and 27.96/38.59 for four batched sequences.
These include device transfer and exclude tokenization. Small differences
do not establish speedup. Jev network p50/p95 205.68/248.02 ms is
not hardware matched. [API rate](https://docs.typesafe.ai/models.md)
implies about $0.0024 for 112,606 input tokens. Modal app
ap-K8atQzL0ifZpXGcwzLBZjk used $0.03925048 in reported credits,
billed $0.

Run experiments.ray145_data with archived local inputs from 14.2–14.4.
The offline scorer experiments.ray145_eval verifies hashes and token
identity of previously scored inputs. The fresh comparisons use the
same GPU process. Older Qwen and Nova-14.4 results are archived.
Use experiments.ray145_diagnostic to reproduce the ranking analysis.
The default CLI remains unchanged. Research inference with local Qwen:

```python
from experiments.ray145_predict import Decision
ray = Decision()
ray("The parcel arrived broken.", "Was the parcel damaged?")
ray("The parcel arrived broken.", "Was the parcel damaged?", calibrate=False, reverse=False)
```
