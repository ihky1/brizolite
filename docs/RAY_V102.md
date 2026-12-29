# brizolite Ray Core-10.2 · Decision Distillation

## Locked design

One bounded H100 request, 2200 seconds, no automatic retries, training
seed 17, generation seed 102. Two epochs with matching batches. Compare
the multilingual arm against the two-encoder control. Both inherit the
same E5 layers from [Core-10.1](RAY_V101.md), initialize the same
four-way head and update only that head and the top two E5 layers.
The control also reads frozen Core-10 features. The E5 arm zeros those
256 coordinates without loading Ettin. The experiment is confined to
judgment. Existing ranking, action and rule routes stay on Core-10.

Primary endpoint is exact paired correctness at .4/.6 on held domains
and new resource wording (cost, time and advice, macro). Secondary
checks include uncertainty type, natural teacher agreement and MSE,
latency, frozen-route retention and Yesman agreement. New uncertainty
outputs are diagnostics. The public scalar score retains its contract.
Use E5 as the compact candidate and dual as the control. Do not select
weights, thresholds or calibration on Yesman. Compare against Core-10,
Core-10.1 and archived Jev with the same 158 rows, grouping translations
by scenario for bootstrap intervals. Categories use the unchanged 10.1
descriptor retrieval and are excluded from verdict latency.

[Qwen3-14B](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18)
Apache 2.0, locally scored A/B/C/D soft labels, no thinking. Generate
new question/background pairs in four languages. Separate topic slices
26/3/3 of the 32 generation domains before deriving examples. Same broad
topic inventory as 10.1, so holdout applies only to this generation.
Expand feasible proposals into 10 groups of eight controlled examples
each. Count rows separately from original situations. The template for
uncertainty explicitly states whether a fact is missing or the outcome
is unknowable. This measures cue recognition. Replay the 10.1 training
portion of ETHICS and COPA. Hash the whole corpus. Calibrate five
families separately by categorical log loss on held-out calibration
topics. Advice and feasibility use teacher ratings for calibration.

Free credits ≥$4 and workspace spend cap $0 confirmed before launch.
Resource quantities vary deterministically by question and variant.
The separate 16 hand-written pairs and eight uncertainty prompts in
ray102_contrast.py are exploratory diagnostics outside the training
bundle. No threshold or parameter updates on these checks.

The initial Modal process exited on a TLS connection reset before loading
the teacher or training. Billing showed $0 due. A separately authorized
replacement run uses the same schedule with resumable HTTP file transfers
and SHA256 verification, no training retries. Credits ≥$3 and cap $0
reconfirmed. Timeout reduced to 1800 seconds.

## Results

[Training](../checkpoints/ray-v10.2/training.json) · [Yesman](../checkpoints/ray-v10.2/yesman.json)
· [Hand-written pairs](../checkpoints/ray-v10.2/contrast.json) · [Retention](../checkpoints/ray-v10.2/retention.json)
· [Masking](../checkpoints/ray-v10.2/masking.json)

Modal supplied an NVIDIA H200. Teacher download, generation and rating
took 344.57 s. 2154 unique questions, 8616 ratings. Controlled rows
123360/14240/14240 and natural Qwen ratings 7000/808/808 by split.
5604 replay rows available. The 151840 controlled rows are variations of
1898 proposals (80 rows each). The large count represents
template expansion. Qwen3-14B is larger than the prior 8B teacher.
Relative teacher quality was not independently established.

| Configuration | E5 | E5 + Ettin |
|---|---:|---:|
| Total parameters |117,919,236|186,663,462|
| Trainable |3,814,404|3,814,404|
| Preparation + training s |10.18 + 91.38|52.42 + 84.97|
| Peak student GPU allocated GB |1.13|1.41|
| Paired cost / time / advice % |0 / 0 / 49.27|0 / 0 / 49.66|
| Primary macro paired % |16.42|16.55|
| Teacher four-way agreement % |74.75|75.12|
| Natural MSE before → after calibration |.0410 → .0377|.0392 → .0365|
| Hand-written pairs ordered / 16 |9|12|
| Hand-written pairs both correct / 16 |0|0|
| Uncertainty type on eight indirect probes |2|3|

The primary test contains 1780 pairs per criterion, with repeated
questions. No item-level bootstrap for generated pairs was retained.
Both arms classified the explicit uncertainty cues perfectly, yet
struggled with indirect cues. Core-10.1 ordered 8/16 and solved 0/16
strict pairs. These small diagnostics do not establish numeric reasoning.

| Yesman | Core-10 | 10.1 | 10.2 E5 | 10.2 dual | Jev |
|---|---:|---:|---:|---:|---:|
| Verdict matches / 158 |45|51|74|70|reference|
| Yes / Maybe / No |6/41/111|34/106/18|21/108/29|25/98/35|50/49/59|
| Mean absolute gap |.303|.185|.166|.185|0|
| Same across four languages / 18 |0|3|6|5|12|
| Real choices accepted / 64 |45|50|35|28|64|
| Nonsense rejected / 8 |2|5|6|5|8|
| Feasibility Brier |.247|.177|.256|.294|.009|
| Subquestion matches / 216 |70|56|66|59|reference|
| Verdict p50 / p95 ms |unmatched|41.64 / 58.59|10.01 / 25.87|41.52 / 58.38|unmeasured|

Latency includes tokenization on one arm64 CPU thread with ten warm-ups
and 158 single verdicts, excluding loading and topic retrieval.
E5 vs 10.1 gained 14.56 pp [5.49, 24.05], dual vs 10.1 gained 12.03
[3.01, 21.34]. E5 vs dual gained 2.53 [−3.70, 8.72]. Paired percentile
intervals resample 61 scenario IDs 5000 times conditional on the seed.
Thirty verdicts differ between arms. No exact normalized question overlap
with the generated and replay question hashes. Yesman is repeatedly
observed, with no advice gold labels. The feasibility regression and
failure on numerical pairs preclude general promotion.

Prefer E5 alone for experimental judgment, keep the original Core-10
for rules, retrieval and actions. Those routes were not modified or
remeasured. E5 alone does not implement them. The 10.1 feature-masking
diagnostic changes the input distribution and cannot replace training
both arms. Avoid interpreting shared language agreement as accuracy.

## Reproduction

Use the [10.1 source bundle and pinned E5 MIT snapshot](RAY_V101.md).
Copy runs/ray101/data.zip to runs/ray102/data.zip. The launcher includes
the frozen Core-10 and 10.1 deltas. Only after verifying credit and
cap run experiments.modal_ray102 with MODAL_ZERO_SPEND_CONFIRMED=yes.
Copy runs/ray102-model outputs to checkpoints/ray-v10.2. Run modules
experiments.ray102_contrast and experiments.ray102_retention locally.
With the original private 10.1 evaluation, run experiments.ray102_mask
and experiments.ray102_eval followed by experiments.ray102_report.
No Yesman rows are sent to Modal. Generated raw text is ephemeral,
so sampling is seed-controlled but not bitwise reproducible across GPUs.

```python
from experiments.ray_v102 import Decision
model = Decision('e5').load()  # or 'dual'
print(model.judge('Should I take the ferry?', 'The crossing is cancelled.'))
```

On the 674 previously held-out ETHICS and binary COPA rows, macro accuracy
across four tasks was 60.47% for Core-10.1, 62.52% for E5 and 64.81% for
dual. The additional encoder may help on some English tasks. This is a
single-seed diagnostic, with 62 COPA candidate rows from 31 pairs.
