# brizolite Ray Nova-12.7 · Semantic Invariance

## Preregistered protocol

One seed 17, one H100 job in ihky1, 620 s maximum, no retries.
Confirmed zero spend cap. Conservative remaining free credit floor
$1.13, reserve $0.992. Separate TypeSafe ceiling $1 across studies.
Primary endpoint is exact correctness over all four variants per context.
Use 5,000 paired group resamples stratified by task. Also report
accuracy, pair correctness, agreement, polarity change, Brier, ECE,
retention and latency. Each task contributes 40 contexts, 20 per
underlying label. Jev 1.16 receives the same 640 fresh independent
questions. No task labels or grouping metadata at decision time.

Start at [12.6 supervised](RAY_V126.md). Compare unchanged parent,
BCE on augmented data, and matched BCE plus consistency and signed
contrast. Train one shuffled epoch on 1,984 groups of four and 2,048
inventory replay rows. Draw from twenty phrasings per known skill.
Measure unknown task detection separately using a small binary router
trained with language edit commands as proxy negatives. Keep the
universal model as the default decision path even on flagged tasks.
No threshold selection on test. Secondary Prism diagnostic starts
from [12.3 control and joint](RAY_V123.md), runs identical updates,
and disables feedback on both. This tests that earlier auxiliary
training package only. It cannot remove all Prism history from 12.6.

## Results

[Scores and paired intervals](../checkpoints/ray-v12.7/summary.json) ·
[Adapters](../checkpoints/ray-v12.7/) · [Jev responses](../checkpoints/ray-v12.7/jev.json) ·
[CPU audit](../checkpoints/ray-v12.7/audit.json)

Each group has two direct formulations and two reversed questions.
Positive and negative refer to question polarity, independent of the
underlying balanced label. Counts are correct decisions. All rows scored.

| System | Direct /320 | Reversed /320 | Total /640 | Exact /160 | Prior /640 | Prior reworded /636 |
|---|---:|---:|---:|---:|---:|---:|
| Jev 1.16 | 280 | 285 | 565 | 132 | — | — |
| Nova-12.6 supervised | 249 | 159 | 408 | 34 | 523 | 478 |
| 12.7 augmentation only | 242 | 179 | 421 | 40 | 521 | 490 |
| 12.7 invariant | 239 | 169 | 408 | 35 | 523 | 487 |
| 12.3 control + same invariant updates | 232 | 203 | 435 | 50 | 464 | 436 |
| 12.3 joint + same invariant updates | 235 | 194 | 429 | 52 | 472 | 435 |

Primary improvement over 12.6 was +0.63 pp exact [−4.38, 5.00].
Decision accuracy was unchanged [−3.13, 2.97] and trailed Jev by
24.53 pp [−29.69, −19.22]. The penalty arm lost 2.03 pp accuracy to
augmentation alone [−3.91, −0.16]. Augmentation versus parent gained
2.03 pp [−1.56, 5.31]. Intervals reflect context resampling, not seed
variation or selection across multiple experiments. The 12.6 rerun on
the old panel differs by one answer from the original 522/640. No
promotion. No new Jev calls for the old panel.

| Correct /160 | Bank | BoolQ | PAWS | SST-2 | Agreement % | Flip % | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 12.6 | 106 | 90 | 94 | 118 | 78.75 | 44.38 | .2384 | .1102 |
| Augmentation | 103 | 99 | 102 | 117 | 74.06 | 55.31 | .2137 | .0526 |
| Invariant | 101 | 94 | 96 | 117 | 73.13 | 53.75 | .2155 | .0692 |
| Jev | 136 | 147 | 129 | 153 | 94.69 | 92.81 | .0881 | .0287 |

The invariant objective adds within-polarity probability agreement
and a signed logit margin between opposing questions. Consistency
actually declined. Reversal improved at the expense of direct accuracy.
Bank had 68/80 direct and 33/80 reversed, versus 66/80 and 70/80
for Jev. Templates, meta-questions and label ambiguity limit interpretation.
The new detector's AUROC was 0.570. At .5 it flagged zero rows,
including zero of 320 unseen-task questions. Its synthetic proxy failed
to generalize. Keep it diagnostic. No automatic fallback.

### Did Prism explain the old result?

No direct JEPA inference runs here. Both earlier branches received
identical 312-step follow-up training. Prior joint training changed
accuracy by −0.94 pp [−2.97, 1.09] and exact by +1.25 pp [−3.13, 5.62].
The comparison includes the entire earlier joint objective and is
inconclusive. Nova-12.6 inherited that lineage. It is not possible
to isolate the full history from this comparison. The older high score
involved Qwen pretraining and task-matched fine-tuning, shared formats,
and a narrower task sample. OpenJev was not benchmarked.

## Data and reproduction

[Generator](../experiments/ray127_data.py) · [Digests](../checkpoints/ray-v12.7/data.json).
Use the previous local 12.5 and 12.6 packs plus [PAWS labeled final test](https://huggingface.co/datasets/google-research-datasets/paws/tree/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final)
and [SST-2 validation](https://huggingface.co/datasets/stanfordnlp/sst2/tree/8d51e7e4887a4caaa95b3fbebbf53c0490b58bbb/data)
as runs/ray127/paws.parquet and sst.parquet. Evaluation only, no raw
text redistribution or license clearance inferred. Bank and BoolQ use
public splits with selected training and prior benchmark contexts excluded.
The additional tasks are unseen in this study's adapter training.
Pretraining exposure is unknown. All 640 token sequences unique with
no exact matches to current training or the 12.6 blind pack.
Run experiments.ray127_data followed by experiments.ray127_eval for
offline scoring using cached predictions and experiments.ray127_runtime
for the CPU check. No fresh API calls needed. No CLI default changes.

[Runtime](../checkpoints/ray-v12.7/training.json). H100 80 GB, timed
worker stage 169.44 s, peak allocated 12.39 GB. Qwen 596,049,920 plus
1,278,209 trained per adapter, 597,328,129 total. Optional detector adds
266,466 parameters trained in 0.83 s. Decision p50/p95 milliseconds,
5 warmups and 20 measurements per batch size, excluding string
tokenization and detector. Parent timed first. No speedup claim.

| Variant | Train s | Batch 1 | Batch 8 |
|---|---:|---:|---:|
| 12.6 | — | 36.40/44.45 | 34.97/47.47 |
| BCE | 36.87 | 28.47/28.81 | 28.32/29.25 |
| Invariant | 36.34 | 29.25/30.86 | 28.27/28.57 |
| Control lineage | 36.49 | 28.47/28.88 | 28.24/28.66 |
| Joint lineage | 36.56 | 28.32/28.71 | 28.36/28.77 |

Mac CPU agreed with GPU on 32/32 decisions and 32/32 detector flags.
Modal metered $0.22578, billed $0. Jev 1.16 used 213,624 input tokens
(about $0.0045 at [introductory pricing](https://docs.typesafe.ai/models.md)).
Network p50/p95 216.62/297.55 ms, not directly comparable to GPU latency.
