# brizolite Ray Nova-12.1 · Decision Alignment

Pre-training plan. Same Qwen3-0.6B post-trained snapshot and tokenization
as [Nova-12](RAY_V12.md). Start each arm from original weights. Seed 17.
Use one H100 job with a 295 s limit and zero retries in ihky1, confirmed
zero spend cap. The prior $3 floor minus subsequent usage leaves about
$0.497. Budget up to $0.47 including startup and transfer. No paid runs.

Primary outcome is all four correct in the same 160 known development
squares. Compare to Nova-12 (all four modes) and archived Jev 1.16 on
identical 640 inputs. Report unparsed responses as failures. Score each
response independently. No Jev labels or benchmark answers sent to GPU.
Secondary outcomes include individual accuracy, opposite and fact pairs,
calibration, five-panel macro transfer, latency, memory and retention.
Use 5000 resamples over eight templates and matched items within panels.
No inference about unseen domains or seed variance.

Native greedy decoding is capped at eight new tokens in non-thinking mode.
The matched thinking condition has 256 new tokens including reasoning.
Only the final leading Yes/No after the closing tag counts in that arm.
Do not store intermediate generations. These two arms run only on the
640 inputs. Unparsed cases and time limits matter for interpretation.

The one-pass heads use a 128-unit MLP on a normalized last token.
Last uses BCE only. Pair adds a margin ranking term for all four edges
of each synthetic square. Multi adds masked mean pooling from layers
9, 18 and 28. Bidir uses that same head with noncausal attention across
all 28 blocks, masking padded keys. LoRA uses Pair with rank 8 and
scale 2 in Q and V of all 28 blocks. Frozen cached features and LoRA
use the same 384 batches of 64, one epoch. Compare Pair against Last,
Multi against Pair, Bidir against Multi and LoRA against Pair.

Training doubles Nova-12's rows. 12288 synthetic from ray111_data,
8192 SNLI train and 4096 BoolQ train, retaining the previous 12288
examples. Exact ordered test inputs match the prior token manifest.
[Data](../checkpoints/ray-v12.1/data.json) contains digests. Source
licenses, ranking and action pools and prompt length limits follow Nova-12.

## Reproduction and limitations

Use the [Nova-12 base snapshot](RAY_V12.md) with its verified SHA256,
previous token archive and original training sources. In order run
experiments.ray121_data, experiments.modal_ray121 in the Modal environment
under the free-only policy, then copy the verified files from
runs/ray121/verified into checkpoints/ray-v12.1. Run experiments.ray121_eval
and experiments.ray121_audit locally. No new Jev API calls are needed.

For inference on CPU, the Python entry point accepts a list of document
and question pairs. It returns uncalibrated probabilities, with a threshold
of 0.5. Pass multiple pairs per call to amortize loading the backbone.

```python
from experiments.ray_v121 import predict
p = predict([("The store is closed.", "Is the store open?")], mode="pair")
```

The trainable one-pass models start with random classifier weights rather
than the prior Yes/No projection. The Last control isolates the pair loss.
In synthetic batches the margin-free logistic ranking loss compares the
positive response against both negatives for each fact and question.
No grouped inputs or explicit ordering hints at inference. The three
pooled states are concatenated with the normalized final token. The
bidirectional condition removes the causal mask on all tokens and layers
but does not update Qwen itself. For all-layer LoRA only the 112 rank
matrices and classifier are trainable. Its loss matches Pair. Prior Nova-12
had different data size, head, optimizer settings and batching, so the
historical delta cannot identify a data scaling effect in isolation.

Reported one-pass GPU latency includes tensor construction from tokens,
transfer and full forward computation on the same H100. Excludes string
tokenization and cold start. Five warm-up batches and 20 measurements
each at batch sizes 1 and 8. Frozen head training times exclude cached
feature extraction. Native greedy generation uses two batches of 320
per condition and is timed separately, without a latency ratio to remote
Jev. Missing responses fail the primary endpoint even when the expected
answer is negative. The 256-token limit means this assesses a bounded
thinking policy. Only label and token count retained for each generation.
No direct tests of Yesman, structured rule decoding, RSS or interactive
interfaces. CLI and Inspector defaults unchanged.

## Results

[Scores and intervals](../checkpoints/ray-v12.1/summary.json) ·
[Training](../checkpoints/ray-v12.1/training.json) ·
[Adapters and heads](../checkpoints/ray-v12.1/)

| Model | Correct / 640 | Complete groups / 160 | Five-panel macro × 100 |
|---|---:|---:|---:|
| Jev 1.16 (archived) | 640 | 160 | — |
| Core-11.1 | 304 | 11 | 55.66 |
| Nova-12 base | 320 | 0 | 47.14 |
| Nova-12 frozen | 320 | 0 | 44.92 |
| Nova-12 upper LoRA | 324 | 0 | 44.89 |
| Nova-12 partial | 335 | 0 | 44.84 |
| Native | 320 | 0 | — |
| Thinking | 330 | 9 | — |
| Last | 321 | 0 | 47.93 |
| Pair | 329 | 0 | 49.21 |
| Multi | 325 | 0 | 49.48 |
| Bidir | 320 | 0 | 41.11 |
| **Pair + all-layer LoRA** | **499** | **67** | **56.47** |

Native always answered yes. Thinking returned 477 parseable answers
(330 correct), with 163 failures to parse and 165 generations reaching
the cap. Total generation time was 1.15 s native and 22.90 s thinking.

Against Nova-12 partial, all-layer LoRA gained 25.63 percentage points
on individual decisions and 41.88 on complete groups (95% template
bootstrap interval +12.50 to +73.75). Macro gained 11.63 points
[9.08, 14.12]. Training data and heads changed too. The matched Pair
comparison isolates the adapter training setup more closely and gives
+7.26 macro points [4.88, 9.69]. One seed, 24,576 examples (22,746 distinct).

| Panel × 100 | Nova-12 partial | Pair + LoRA |
|---|---:|---:|
| RTE | 54.51 | 71.12 |
| COPA | 71 | 75 |
| BoolQ | 48.65 | 73.98 |
| SciFact nDCG@10 | 45.93 | 54.46 |
| Alchemy | 4.12 | 7.79 |

Core-11.1 with dedicated heads still leads on Alchemy (47.27) and
SciFact (59.22). LoRA gets both opposite questions right in 204/320
pairs and both fact variants in 202/320. Brier improves from 0.28005
to 0.17763, yet mean confidence reaches 93.19% with ECE 0.1661.

| LoRA template | Correct / 80 | Complete / 20 |
|---|---:|---:|
| Resource EN | 40 | 0 |
| Duration EN | 46 | 0 |
| Distance EN | 80 | 20 |
| Sorting EN | 49 | 0 |
| Resource UK | 68 | 8 |
| Duration UK | 57 | 0 |
| Distance ES | 80 | 20 |
| Sorting FR | 79 | 19 |

Three templates account for 59 of 67 complete groups. For every English
battery example the model answers YNYN against YNNY, overlooking a
shortfall when the available supply changes. Language and template are
confounded. Keep the adapter as a research candidate. Next test fresh
domains with multiple paraphrases per language and balanced changes in
resource sufficiency before promoting it.

## Runtime and reproduction

H100 80 GB, 384 steps per arm, 596,049,920 base parameters. Add the
trainable count below for total parameters. Times in seconds for training
and milliseconds per batch for inference (p50 / p95).

| Arm | Trainable | Train | Batch 1 | Batch 8 |
|---|---:|---:|---:|---:|
| Last | 131,329 | 0.45 | 23.02 / 23.30 | 23.13 / 33.50 |
| Pair | 131,329 | 0.38 | 23.08 / 23.47 | 23.11 / 23.41 |
| Multi | 524,545 | 0.38 | 24.35 / 24.57 | 24.34 / 24.56 |
| Bidir | 524,545 | 0.40 | 19.29 / 19.34 | 19.12 / 19.21 |
| Pair + LoRA | 1,278,209 | 39.05 | 29.44 / 30.21 | 28.87 / 30.49 |

Worker time 151.8 s including causal and bidirectional feature caches
(29.13 and 27.19 s). Peak GPU memory 23.58 GB. Modal metered $0.20761,
fully covered by credits. [Mac CPU audit](../checkpoints/ray-v12.1/audit.json)
used one group per template. Decisions matched GPU on 32/32 for each
arm except Multi (31/32). Logits differ across devices. This spot check
does not replicate the full evaluation.
