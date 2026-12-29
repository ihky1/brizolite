# brizolite Ray Core-10.3 · Unified Multilingual Backbone

## Locked design

One seed 17. One bounded Modal H100 request, 950 seconds, no retries.
The confirmed zero spend cap and last confirmed ≥$3 minus subsequent
metered use leave ≥$1.89. At H200, 6 CPU and 32 GiB rates the requested
budget is under $1.50 including modest output transfer.
One E5 small backbone from [10.2](RAY_V102.md), frozen judgment head.
Transfer the [Core-10](RAY_V10.md) task contracts using a shared
192-dimensional attention layer and learned outputs. No Ettin at inference.
Core indicates research lineage here. This E5 checkpoint is larger than 68M.

Primary endpoint repeats the Core-10 five-panel index, paired 5000
bootstrap draws conditional on examples. Compare rules, calibration,
latency, JEPA alignment, judgment retention vs E5 and dual 10.2.
Only compare supported routes. New objective four-language pairs and
Jev API comparisons are secondary. No Yesman inputs sent to either service.

Two epochs of 640000 rows selected by group from the v10 corpus
(seed 103, 128k pairs, 160k ranking, 120k inference, 40k BoolQ, 96k
negation/table/update, 96k action). Same source licenses and splits.
Decode previously truncated training inputs and re-tokenize with E5,
up to 128 tokens per pair. SHA256
b5debeec2d2015fab74488a37fdd949178caafc52fa97ea75c782b3c343f5316.
Replay 80 of 80k rule examples per step and 32 of 16384 Prism v0.7
targets on alternating steps. Budget, training method, tokenizer and
model size differ from Ettin. Compare complete systems.

## Interface and limits

The single E5 is the 10.2 E5-only checkpoint. Its frozen decision head
retains four-way uncertainty scoring with a 512-token input budget. The
new text-pair route has a separate 128-token budget. Candidate scoring,
binary answers, ranking, actions and state prediction share an extra
attention layer. The eleven-slot rule decoder shares its token features.
State alignment targets come from frozen Prism JEPA, never the API.
The trained delta requires the E5 snapshot and 10.2 E5 delta, with no
Ettin checkpoint at inference. Existing production CLI and Inspector
defaults remain unchanged.

```python
from experiments.ray_v103 import Unified
model = Unified().load()
model.choose("The shop is closed.", "What can I do?", ["Wait", "Shop now"])
model.score([("Penguins swim.", "Which birds swim?")], "ranking")
model.predict(["Finish first or third."])
model.judge("Should I book a seat?", "The concert is sold out.")
```

## New multilingual comparison

12 original fact contrasts, each shown in English, Ukrainian, Spanish
and French, two labels each. 96 binary decisions per model. The six
families cover capacity, time, exceptions, binding, updates and
conditions. English, Spanish, French and Ukrainian versions share
scenario IDs. Decisions use probability above .5, ties go to No.
Strict pairs require >.6 and <.4. Confidence intervals resample the
12 scenario groups. The small synthetic battery is diagnostic only.

Pinned Jev versions received the same context and question as state and
Noul instruction. No personal data, no training or selection using Jev.
Core-10 and 10.3 use their binary classifiers. For the 10.2 controls
the question is the custom judgment criterion, an unmatched task.
Core-10.3 retains the identical E5 criterion route. Questions are
contextual facts, not requests for subjective recommendations. Jev
latency includes network overhead and is not comparable to local CPU.

[Live comparison](../checkpoints/ray-v10.3/jev.json) · [Direction](../checkpoints/ray-v10.3/direction.json)
· [Cases](../experiments/ray103_jev.py)

| Model | Correct / 96 | Both / 48 | Changed / 48 | Correct direction / 48 | Brier |
|---|---:|---:|---:|---:|---:|
| Jev 1.14.0 |94|46|46|48|.017|
| Jev 1.16.0 |93|45|45|48|.020|
| Core-10 Ettin |49|1|1|22|.307|
| 10.2 E5 criterion |49|2|3|25|.272|
| 10.2 dual criterion |47|2|5|18|.282|
| Core-10.3 binary |50|2|2|15|.317|

No Ray variant solved both sides of any pair at the stricter .4/.6
thresholds. For Core-10.3, the conditional 95% paired interval is 0–12.5%.
For Jev 1.14 and 1.16 the intervals are 87.5–100% and 83.3–100%.
Both Jev versions returned all 96 answers. Each used 28,973 input
tokens. Standard rate upper estimate for the total is $0.00244 per
[TypeSafe pricing](https://docs.typesafe.ai/models.md). No paid API
requests are necessary to inspect the saved scores.

## Training and reproduction

[Training manifest](../checkpoints/ray-v10.3/training.json). H100 80GB,
5002 optimization steps, 137.56 s, 1.40 GB peak PyTorch allocation.
118,659,426 total parameters, 740,190 trained. The frozen parent includes
its judgment classifier. [Yesman retention](../checkpoints/ray-v10.3/retention.json)
on 158 prior inputs has a maximum probability difference below 0.000001,
preserving the 74/158 agreements with Jev. No fresh Yesman API calls.

Run experiments.ray103_data on the existing v10 training archive.
After checking budget, use experiments.modal_ray103 in the Modal environment
with MODAL_ZERO_SPEND_CONFIRMED=yes once. Preserve prior weights.
For new public API measurements run experiments.ray103_jev only with a
budget and provide a key at the hidden prompt. For private retention,
experiments.ray103_eval --diagnostics also needs the ignored 10.2
Yesman results. Run experiments.ray103_eval without flags to reproduce
the five panels, then experiments.ray103_plans and experiments.ray103_report.

## Matched evaluation

[Scores](../checkpoints/ray-v10.3/summary.json) in percent or points on a 100-point scale.

| Panel | n | Core-10 Ettin | Core-10.3 E5 |
|---|---:|---:|---:|
| RTE | 277 | 56.68 | 51.62 |
| COPA | 100 | 60.00 | 53.00 |
| BoolQ | 3270 | 64.07 | 65.81 |
| SciFact nDCG@10 | 300 | 54.42 | 55.88 |
| Alchemy | 899 | 36.60 | 37.37 |
| Macro | 5 panels | 54.35 | 52.74 |

Delta −1.62 points before rounding, conditional 95% interval [−4.61, +1.37].
This one seed cannot establish equivalence. BM25 still scores 66.17 on SciFact.
BoolQ Brier improved from 0.2212 to 0.2159. Across 368 rules, exact
accuracy rose from 40.16 to 41.09, paired macro from 14.12 to 18.06
and bit Brier fell from 0.277 to 0.196. Shared E5 category retrieval
matched 32 of 72 Yesman labels. Judgment retention alone does not
guarantee category retention.

Single binary pair including tokenization on the same arm64 CPU, one
thread, 20 warm-ups then 256 timed calls. Median/p95 fell from
33.97/40.21 to 12.97/22.72 ms. Ettin pads to 112 and E5 uses dynamic
padding up to 128. This speedup applies to these inference paths.

## Planning regression

[Planning diagnostics](../checkpoints/ray-v10.3/plans.json).
Single-transition projection exact fell from 31.05 to 5.76% on 1024
examples (copy 34.67%, gold actions 100%), and from 3.29 to 1.05%
on 669 changed states. Across 512 scenes and 1536 two-step plans,
projection-only final accuracy fell from 9.11 to 2.34%, both steps
from 8.01 to 1.69%, changed from 1.54 to 1.32%, causal pairs stayed at zero.

Separate frozen Prism v0.7 bound 72.40% of commands with 8/3072
unhandled. CE and JEPA tied at 60.81% final, 60.68% both steps,
60.18% changed, 37.75% causal, 100% gold and 11.39% copy.
On 27576 correlated choices with Prism forecasts, Ray plan selection
fell from 53.97 to 34.47% (first option 32.75%). With perfect states
it fell from 68.11 to 39.54%. Keep Ettin for planning. Prioritize
contrasting near-identical state descriptions with opposite goal labels
before scaling the encoder.
