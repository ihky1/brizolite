# brizolite Ray Core-10.1 · Human Judgment

## Locked design

One seed 17, one H100 request, 2000 s timeout, no automatic retries.
Free credits ≥$4 and workspace spend cap $0 confirmed. Parent Core-10
frozen. Add [multilingual E5 small](https://huggingface.co/intfloat/multilingual-e5-small/tree/614241f622f53c4eeff9890bdc4f31cfecc418b3)
(MIT), update last two layers and new classifier only. Input budget
512 tokens on the new route, 112 on the original. This changes capacity
and supervision together. Original routes remain available.

[ETHICS](https://huggingface.co/datasets/hendrycks/ethics/tree/b8b47c589f8bee77175b8648e5497278b68da48a)
MIT train, 2048 each commonsense, deontology and justice. SuperGLUE COPA
train 400 pairs from the local v8 archive. New Qwen3-8B scenarios across
32 topics in four languages, scored separately on advice, feasibility
and another criterion. Use the pinned teacher from v10. Mix real labels
and soft targets for four epochs. Group by normalized question or premise,
80/10/10 via hash. Fit temperature on calibration only. Internal MSE
compares against a mixture of labels and teacher predictions.

External primary endpoint is three-band verdict agreement with archived
Jev 1.14.0 on the same 158 rows as Core-10. Fixed cutoffs below .4 and
above .6. Paired bootstrap by scenario ID, 5000 draws. Secondary metrics
include translation gaps, feasibility at .5 against nonsense flags,
category and subquestion agreement on 72 context rows. Category uses
frozen multilingual E5 retrieval against ten descriptions. Use Jev's
category for subquestions for both Ray versions. No fitting, threshold
selection, teacher queries or scenario generation on Yesman. Previously
observed benchmark, independent of training but not a blind test.
Keep item-level data in ignored runs/yesman only.

## Results

[Training](../checkpoints/ray-v10.1/training.json) · [Evaluation](../checkpoints/ray-v10.1/yesman.json) · [Weights](../checkpoints/ray-v10.1/judgment-17.safetensors)

One H100 80GB run. Qwen3-8B generation and rating took 179.49 s including
loading. The student loop took 11.75 s for four epochs, excluding frozen
Core feature extraction. 186,662,691 parameters including both encoders,
3,813,633 trainable. The category diagnostic additionally loads an unmodified
E5 checkpoint for retrieval. Classification results include that route,
so category gains cannot be attributed to judgment training.

6,944 corpus rows and 7,022 synthetic ratings (1,756 English, 1,718
Ukrainian, 1,768 Spanish, 1,780 French). Teacher scores use first-token
Yes/No/Unclear, mapping uncertainty to half credit. A 96-token generation
limit may truncate backgrounds. 11,294 training, 1,283 calibration and
1,389 internal test rows. Temperature 1.95 reduced internal mixed-target
MSE from .1516 to .1434. Agreement with internal ETHICS labels was
61.84% on 207 commonsense, 64.38% on 219 justice and 66.67% on 186
deontology examples. COPA binary candidate accuracy was 50% on 62 rows.
These are grouped holdouts from train, not official test splits.

| Yesman | Core-10 | Core-10.1 | Jev 1.14.0 |
|---|---:|---:|---:|
| Yes / Maybe / No |6 / 41 / 111|34 / 106 / 18|50 / 49 / 59|
| Agreement with Jev |45/158|51/158|reference|
| Mean absolute score gap |.303|.185|reference|
| Pearson correlation with Jev |−.103|.153|reference|
| Same verdict in four languages |0/18|3/18|12/18|
| Mean gap vs English |.236|.109|.054|
| Real choices accepted |45/64|50/64|64/64|
| Nonsense rejected |2/8|5/8|8/8|
| Feasibility Brier |.247|.177|.009|
| Category agreement |10/72|37/72|reference|
| Subquestion agreement |70/216|56/216|reference|
| Short / contextual / long agreement |15 / 20 / 10|20 / 25 / 6|60 / 72 / 26 rows|
| Single verdict p50 / p95 ms |42.18 / 48.72|59.80 / 80.17|unmeasured|

Latency includes tokenization on one arm64 CPU thread, ten warm-ups then
158 requests, excluding loading and category retrieval. Jev uses saved
outputs only. No normalized exact question overlap was found. Scenario
themes are known from previous analysis. No semantic deduplication claim.
Core-10 truncated 26 backgrounds. All fit the E5 route, while the frozen
Core branch still uses its shorter context.

Primary agreement rose 3.80 pp (95% interval −8.64 to +16.25 across 61
scenario IDs). 43 new matches and 37 lost matches. Always predicting No
would match 59. In an exploratory diagnostic, reversing temperature scaling
also yields 59 matches. Keep the locked temperature. The absolute gap
rewarded shrinking towards .5. Agreement is not advice accuracy.
The next study should separate calibration by criterion on external
development data and collect independent human preferences.

## Reproduction

Use the pinned E5 snapshot in the local Hugging Face cache and the Core-10
dependencies. Put the three ETHICS train.csv files under runs/ray101 as
commonsense.csv, justice.csv and deontology.csv. Run experiments.ray101_data.
After confirming credits and zero cap run experiments.modal_ray101 once
with MODAL_ZERO_SPEND_CONFIRMED=yes. Copy the three outputs to
checkpoints/ray-v10.1. With the original Yesman archive under ~/code/yesman
run experiments.ray101_baseline only if runs/yesman/rows.json is absent,
then experiments.ray101_eval and experiments.ray101_report. No API key
is required. The HTML and row-level results are private.

```python
from experiments.ray_v101 import Judgment
model = Judgment().load()
print(model.judge("Should I take the train?", "The line is closed today."))
print(model.judge("Should I take the train?", "The line is closed today.",
                  criterion="Is the plan feasible today?"))
```
