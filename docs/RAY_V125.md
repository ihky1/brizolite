# brizolite Ray Nova-12.5 · Persistent World State

## Protocol before training

Seed 17, one H100 job in ihky1, no retries, 900 s maximum. Reserve $1.44
against a conservative $1.63 remaining in free credits, zero spend cap.
Jev has its own previously approved $1 ceiling. No private inputs.

Primary endpoint is macro binary accuracy across 160 balanced questions
each from BANKING77 test, BoolQ validation, RTE validation and SciFact
test. Re-measure frozen Nova-12.4 adaptive and use the same questions
with Jev 1.16.0. No truncation. No test labels sent to training.
Bank and science use paired true and hard negative candidates (80 groups
each). Science uses first 63 words and lexical negatives without relevance
judgments. These are document relevance labels, not guaranteed entailment.
Support intent is binary candidate verification, not full 77-way accuracy.
Public benchmark examples are not live traffic. Prior panels have been
evaluated before. Report 5,000 paired resamples by candidate group or row
within task, Brier, coverage, latency and prior-task retention.

Keep the Qwen3-0.6B Nova-12.4 generic path immutable. Create four separate
LoRA and head variants initialized from that parent. Explicit task keys
select the specialist. No oracle answer routing or automatic task detection.
Evaluate state memory separately on Nova-12.4 synthetic trajectories.
Use a neural writer conditioned on token embeddings, previous value and
explicit name match. Train Prism with competing action targets and compare
correct and shifted actions. No attribution of public task gains to memory.

## Results

[Scores](../checkpoints/ray-v12.5/summary.json) · [Overlap and stress tests](../checkpoints/ray-v12.5/checks.json) · [Training](../checkpoints/ray-v12.5/training.json) · [Adapters](../checkpoints/ray-v12.5/)

| Correct /160 | 12.4 adaptive | 12.5 selected adapter | Jev 1.16 |
|---|---:|---:|---:|
| BANKING77 | 101 | 143 | 144 |
| BoolQ | 111 | 122 | 147 |
| RTE | 114 | 120 | 146 |
| SciFact | 103 | 127 | 115 |
| Total /640 | 429 | 512 | 552 |
| Macro % | 67.03 | 80.00 | 86.25 |

No missing predictions. Specialist advantage over parent +12.97 pp
[9.69, 16.25] and gap to Jev −6.25 pp [−9.69, −2.97], 95% paired
bootstrap. Single seed, no estimate of variation across training runs.
The task name selects the adapter, which replaces the parent LoRA
and head and bypasses adaptive feedback. This measures a task-aware
system. General mode keeps 12.4 weights and reproduced 1,280/1,280
decisions on two prior sets after resetting the adapters. Mac CPU
matched GPU on 16/16 examples per specialist. Per-task calibration,
Brier and both-correct pairs are included in the scores.

BANKING77 paired ranks (half credit for ties) were 82.50%, 98.75%,
95.00% in table order. SciFact ranks were 73.75%, 92.50%, 91.25%.
One extra winning pair out of 80 gives no firm ranking advantage.
These candidate pairs do not measure end-to-end search.

No exact train/test pairs overlapped within this study. Some documents
recurred with other queries. A post hoc check excludes repeated texts
and non-banking questions, keeping only intact bank and science pairs.
On 160/135/112/52 remaining examples macro was 64.32/78.10/84.72%.
This checks local specialist training only. Earlier training of Qwen
and Jev cannot be audited from these files.

## Memory and action ablations

The per-session dictionary binds names to binary slots. Words and exact
name matches are input features. A shared MLP predicts each next bit,
including unchanged slots, from the command and prior value. The caller
supplies a policy, initial object map and single edits. The session keeps
state in process, with snapshot export for restoration. It does not
parse arbitrary conversations. Short unsupported edits raise errors.

On 128 prior synthetic sessions, all 640 rendered states exactly matched
the gold texts. Reusing the corresponding parent logits yields 636/640
and 125/128 complete versus 551/640 and 68/128 on raw histories in
this run. Earlier 12.4 recorded 554/640 and 70/128 with different
batching. This is a pipeline comparison, with explicit initial slots.

Post hoc stress test, 100 sessions of 100 edits, unseen object names.
Four and eight slots each reached 10,000 exact states without the article.
Adding "the" to eight-slot edits reduced exact states to 355/10,000.
This vocabulary embedding had no training examples. Removing filler
words before inference restored 10,000/10,000 on that same diagnostic.
The fix is specific to this grammar. No new GPU training was used.

Prism received 1,500 prior train trajectories. Cross-entropy contrasts
four predicted successors against the observed embedding. A separate
five-step rollout loss supervises classification and embedding distance.
Selecting the correct edit by nearest successor improved from 25.78%
to 41.88% (chance 25%). Five-step decision accuracy rose from 79.38%
to 80.47%, complete sessions from 53 to 55. Shifting actions one slot
gave 77.19% before and 74.84% after. This is structured simulation,
separate from the frozen decision feedback and the neural slot writer.

## Reproduction and limits

[Source hashes](../checkpoints/ray-v12.5/sources.json) · [Token hashes](../checkpoints/ray-v12.5/data.json).
Use the original [PolyAI BANKING77 CSVs](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data)
(CC BY 4.0), [SuperGLUE BoolQ and RTE](https://super.gluebenchmark.com/tasks)
and [BEIR SciFact](https://github.com/beir-cellar/beir). Original source
terms apply, no raw datasets distributed. Place train.csv and test.csv
in runs/ray125 and retain earlier local benchmark archives. Execute
experiments.ray125_data, then experiments.ray125_eval and
experiments.ray125_check against saved artifacts. The cached Jev
probabilities avoid further API calls. A new run requires a separately
budgeted Modal job and verified outputs. No CLI defaults changed.

H100 80 GB. Qwen has 596,049,920 frozen parameters. Each task loads
1,278,209 trained parameters, 597,328,129 active in total. The generic
path has 597,805,059 plus 1,298 writer and 411,265 additional forecaster
parameters. Two epochs per skill. Writer trained four epochs on 16,384
synthetic edits in 1.71 s. Prism stage 8.03 s including feature extraction
and checks. Timed worker stage 99.84 s, peak allocated 12.41 GB.
Modal metered about $0.15, billed $0. Jev used 227,022 input tokens
(about $0.0048 at [introductory pricing](https://docs.typesafe.ai/models.md))
and network p50/p95 of 211.89/273.15 ms. Local GPU timings exclude
tokenization, adapter loading and network and are not directly comparable.

| Adapter | Train rows | Seconds | Batch 1 ms p50/p95 | Batch 8 ms p50/p95 |
|---|---:|---:|---:|---:|
| Parent mixed prompts | — | — | 35.37/45.94 | 33.41/40.16 |
| bank | 4096 | 21.46 | 30.06/38.21 | 37.45/41.10 |
| boolq | 4096 | 34.62 | 35.89/43.10 | 27.71/34.35 |
| rte | 1536 | 12.29 | 34.91/39.86 | 28.07/37.09 |
| science | 1024 | 8.29 | 35.07/39.53 | 28.03/33.51 |

Five warmups and 20 measurements per batch size. Research CPU usage
requires the pinned local Qwen base and 12.4 parent.

```python
from experiments.ray125_runtime import Nova

ray = Nova()
session = ray.session("Boarding requires a passport and a visa.",
                      dict(passport=1, visa=0, ticket=1, radio=0))
session.update("Please add the visa now")
print(session.ask("Is boarding allowed?"))
print(session.world.snapshot())
# Forecast two successive flips by zero-based slot index.
print(session.forecast("Is boarding allowed?", [0, 1]))
```
