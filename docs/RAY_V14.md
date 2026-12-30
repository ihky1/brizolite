# brizolite Ray Nova-14 · Universal Decision Foundation

## Frozen protocol

One seed (17), ihky1, one H100, 530 seconds, no retries. Reserve $0.85
against a conservative $1.04 in free credits, confirmed zero spend cap.
Keep Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca and
[Nova-12.6 supervised](RAY_V126.md) as the common starting point.
No new Prism training, routing, simulation, paired questions or task keys.
Earlier lineage includes joint training with Prism. No CLI promotion.

Primary endpoint is equal-weight top-one accuracy across eight withheld
families, relative scoring versus frozen parent. Compare independent BCE
under identical examples, batches, initialization and learning rates to
isolate the loss. Relative uses 75% list cross-entropy and 25% independent
BCE on candidate sets. Both use BCE for standalone replay. Report paired
95% intervals by resampling families 5,000 times. Report multiclass Brier
and uniform chance. Freeze the two known 640-question panels as secondary
binary retention diagnostics, with archived Jev 1.16 results only.
No threshold search. Strict positive logit means Yes. Count exact groups
of four on the Nova-13 panel. No model selection on these panels.

[Generator](../experiments/ray14_data.py) uses the first 600 usable
stream entries per source at most, randomizes candidates and excludes
sequences reaching 192 tokens. See [sources](RAY_TASKS.json),
[additional sources](RAY_TRAIN.json), [replay](RAY_V125.md) and
[locks](../checkpoints/ray-v14/data.json) for revisions, licenses and SHA256.
Only token IDs and training labels enter Modal. Evaluation order, family
names and gold labels stay local. BIG-bench train configurations are held
out in this experiment only. Prior Qwen exposure is unknown. Two additional
generated mechanics test circular movement and directed two-hop paths.
The scoring interface sees a single candidate at a time. The model must
learn a common scale within each question. No access to other candidates
unless already present in the source question. Standalone questions use
the original binary prompt. Ordinal choices require explicit level labels.

## Corpus and interface

Each arm sees 7,036 decisions once (15,615 encoded rows, 502 updates).
These comprise 1,660 decisions across 28 public configurations or datasets,
2,304 generated comparisons under 192 priority orders and 3,072 replay
questions equally sampled from four prior training sets. The priority
orders represent one mechanism. They do not constitute 192 independent
domains. Training sets have 2–5 options. Test sets have 2, 4, 5 or 6.
Of 670 held decisions, 63 use six. The strict length filter excludes
longer material and all sampled translation-error questions. The first
600 source rows may be unrepresentative.

[Audit](../checkpoints/ray-v14/audit.json) found zero exact encoded
train/evaluation matches in this run. Of 15,069 distinct training inputs,
139 receive both binary labels. A card can beat one rival and lose to
another. This makes an absolute label noisy even with perfect knowledge
of its attributes. Ranking lets the card keep its score. It still cannot
handle criteria such as “choose the middle value” when no alternatives
are visible to the scorer. If a choice depends on the set, that information
must be present in the question or context.

With a local Qwen snapshot in runs/ray12/base and the saved adapter,
the research API supports a standalone decision or named options.

```python
from experiments.ray14_predict import Decision

ray = Decision()
ray("The train was cancelled.", "Did the train run?")
ray("The train was cancelled.", "What happened?", ["Delay", "Cancellation", "Arrival"])
```

The latter returns softmax weights over the supplied options. There is
no implicit rejection class. A caller can rank passages, proposed actions
or named scale levels this way. Scores do not establish calibration on
those applications. Inputs reaching 192 tokens raise an error. Batching
up to 32 candidates at once still incurs compute per candidate.

## Results

[Scores](../checkpoints/ray-v14/summary.json) · [Training and latency](../checkpoints/ray-v14/training.json) · [Weights](../checkpoints/ray-v14/)

| Held decisions | n | Nova-12.6 | Independent | Relative |
|---|---:|---:|---:|---:|
| Ring | 95 | 18 | 15 | 19 |
| Directed paths | 95 | 9 | 6 | 6 |
| Dates | 80 | 21 | 23 | 26 |
| Logical deduction | 80 | 35 | 38 | 32 |
| Navigation | 80 | 44 | 37 | 42 |
| Humorous edits | 80 | 8 | 13 | 12 |
| Sarcasm | 80 | 35 | 37 | 36 |
| Tracking swaps | 80 | 10 | 7 | 3 |
| Macro accuracy | 670 | 27.46% | 26.98% | 26.88% |
| Macro Brier, lower is better | | .796 | .780 | .810 |

Uniform choice averages 28.42%. Relative minus parent is −0.58 percentage
points (95% interval −3.75 to +2.66), versus independent −0.10
(−3.12 to +2.83). No clear improvement. Only eight families and one seed.
All held decisions scored, no ties. Relative averages 47.55% top confidence,
well above observed accuracy. Six-choice examples are confined to dates,
so this cannot isolate the effect of more options.

| Frozen binary panels | Original /640 | Nova-13 /640 | All four /160 |
|---|---:|---:|---:|
| Nova-12.6 rerun | 523 | 379 | 36 |
| Independent | 525 | 386 | 45 |
| Relative | 522 | 373 | 27 |
| Jev 1.16 cached | 552 | 549 | 120 |

The rerun differs by one answer from the historical 522/640. Batch
composition changed, and the cause has not been isolated. Relative trails
Jev by 4.69 and 27.50 points respectively. These panels differ in both
tasks and wording. They cannot isolate paraphrasing. Jev was not evaluated
on the new families. See JSON for paired stratified intervals and Brier.

[Post hoc diagnostic](../checkpoints/ray-v14/diagnostic.json) reconstructs
each generated candidate and verifies its token IDs against the blind run.
In 85/95 two-hop trials relative chose an immediate neighbor, including 60
dead ends. Only 6/95 reached the target. Parent chose neighbors 81 times.
The failure predates relative training. This suggests testing whether
training on changes to intermediate facts can reduce shortcut decisions.
These results do not identify a parameter ceiling.

H100 80 GB, 596,049,920 base plus 1,278,209 trainable parameters per arm.
Independent trained in 58.17 s, relative in 57.18 s. Peak allocated 12.40 GB
across the process. Relative forward p50/p95 31.28/33.01 ms for one row
and 30.43/31.68 ms per batch of eight, 5 warmups and 20 measurements each,
including input transfer, excluding tokenization. No comparable API latency.
Modal app ap-DhF9X5aYcvBFjsstAVj2Xm used $0.18944335 in credits, billed $0.

## Reproduction

From the repository root with the archived local inputs, run modules
experiments.ray14_data, experiments.ray14_audit, experiments.modal_ray14
(only with a new output location and verified budget), then copy verified
outputs into the study directory and run experiments.ray14_eval and
experiments.ray14_diagnostic. Raw local data caches are excluded from Git.
A CPU smoke check recovered the saved relative adapter, answered No and
selected Cancellation in the examples above, including after reversal.
