# How Nano compares with other System 1 approaches

Here **System 1** means making a bounded decision without generating a chain of
text. We use this as a functional comparison. The systems below have different
training objectives and interfaces.

## Reference systems

[Benchmark conventions](BENCHMARKS.md) · [Versioning](VERSIONING.md)

We select references by task fit and access. A server may run several
models. A listing below does not imply a measured comparison or a popularity rank.

| Reference | Role | Measurement status |
|---|---|---|
| Nano Joint and Reader | Local typed decisions, both with Ettin 17M | Measured below |
| [TypeSafe Jev](https://api.typesafe.ai/docs) | Hosted System One API for typed questions | Vendor latency only |
| [OpenJev](https://github.com/razorback16/openjev) | Open decision server. Pin the server and backend separately | Unmeasured |
| [Liquid d1-2B](https://huggingface.co/LiquidAI/d1-2B) and [JevK5](https://huggingface.co/alibiserikbay/JevK5) | Smaller downloadable decision models for the first external transfer runs | Unmeasured |
| [Cloudflare Clef-Flash](https://huggingface.co/Cloudflare/clef-flash) and [Perplexity pplx-decider-v1.3](https://huggingface.co/perplexity-ai/pplx-decider-v1.3) | Larger decision models for multi-question scoring | Unmeasured |
| [GLiClass](https://github.com/knowledgator/gliclass) and [GLiNER2](https://github.com/fastino-ai/GLiNER2) | Adjacent zero-shot classification and schema extraction | Unmeasured |
| DistilBERT MNLI and MiniLM2 NLI | Local entailment baselines for binary judgments | Measured below |

## Practical checks · Ray v6.5 CLI

With short input windows, the default CLI reached 47.31% on BoolQ validation (always Yes 62.17%). Sorting BM25’s top ten SciFact results by Ray’s relevance answer reduced nDCG@10 from 0.662 to 0.388. The original 0.370 used document IDs by mistake. These zero-shot probes use a single prompt each. [Protocol](PRISM_V010.md) · [Corrected measurements](../checkpoints/ray-v8/v65.json)

## Universal transfer · v6.6

Four held-out operations, 640 scenarios, two questions per scenario.
Balanced Yes/No labels give a 50% chance baseline. The paired change in
accuracy was **+0.36 pp** (95% interval −1.59 to +2.37). The evidence
supports better transfer of familiar rules to new names. Generalization
to new rules remains near chance. **v6.5 remains the CLI default.**

| Joint 17M | New rules | Both phrasings correct | Flip rate ↓ | ECE ↓ | Familiar rules, new names |
|---|---:|---:|---:|---:|---:|
| v6.5 | 50.16% | 32.76% | 34.79% | 23.52% | 51.02% |
| v6.6 Tasks | 50.08% | 29.84% | 40.47% | 14.35% | 61.64% |
| v6.6 KD | 50.70% | 30.26% | 40.89% | 13.38% | 61.04% |
| v6.6 Full | 50.52% | 31.98% | 37.08% | 12.51% | 60.08% |

[Protocol, retention and per-rule results](NANO_V66.md) · [Native inference experiment](NATIVE.md)

## Measured on the same 320 held-out texts

Each text has eight binary judgments. We also flip both target facts through
all four combinations while keeping distractors fixed. A **full table** requires
four correct answers to the same question. Rewording changes six of eight
questions, so two atomic checks stay identical.

| Model | Parameters | Accuracy | Full tables | Reworded accuracy | All 8 correct per text |
|---|---:|---:|---:|---:|---:|
| Majority per operator (ties → No) | — | 62.50% | 0% | 62.50% | 0% |
| Nano v6 Joint | 17.0M | 55.08% | 7.55% | 54.64% | 0.10% |
| Nano v6.1 control | 17.0M | 57.76% | 10.73% | 54.39% | 0% |
| **Nano v6.1 Joint** | **17.0M** | **61.05%** | **10.05%** | **54.24%** | **2.50%** |
| Nano v6.1 Reader | 17.0M | 53.54% | 3.85% | 51.93% | 0.62% |
| Nano v6.2 Mixed Joint | 17.0M | 61.60% | 11.04% | 54.67% | 3.85% |
| **Nano v6.2 Joint** | **17.0M** | **61.11%** | **10.89%** | **54.45%** | **2.71%** |
| Nano v6.2 Reader | 17.0M | 53.84% | 3.59% | 52.08% | 0.42% |
| Nano v6.5 Joint | 17.0M | 66.54% | 16.46% | 58.11% | 6.04% |
| Nano v6.6 Joint | 17.0M | 65.26% | 15.05% | 56.93% | 4.79% |
| [DistilBERT MNLI](https://huggingface.co/typeform/distilbert-base-uncased-mnli) | 67.0M | 59.84% | 3.75% | 60.08% | 7.50% |
| [MiniLM2 NLI](https://huggingface.co/cross-encoder/nli-MiniLM2-L6-H768) | 82.1M | 61.25% | 5.31% | 59.69% | 0% |

Joint v6.5 still leads Nano on full tables in this comparison. Both NLI
baselines handle the changed wording better than v6.6, while v6.6 solves
more full tables on the original wording.

Nano results average three seeds. Nano saw related synthetic examples during
training. The two public NLI checkpoints were evaluated zero-shot. We supplied
the state as premise and removed the question prefix from the claim. We chose
the higher of entailment and contradiction, ignoring neutral, because our test
requires a binary decision. The test assumes material implication. This choice
and the prompt format may disadvantage NLI models. Jev and GLiClass are
design references only. No scores are inferred for them.

[Protocol and breakdown](NANO_V61.md) · [NLI evaluation](../experiments/nli61.py) · [Pinned revisions and scores](../checkpoints/nano-v61/nli.json)

## Response time

Warm CPU inference on Apple M1 with two PyTorch threads. Each cell gives
**median / p95 in milliseconds** over 120 requests after 10 warmups.
We used the same short held-out texts, with one or eight binary questions
per request. Timings include tokenization and score conversion. They exclude
loading weights, network calls and Inspector traces. Nano uses seed 17.

| Model | One question | Eight questions together |
|---|---:|---:|
| Nano v6.1 Reader | 4.25 / 4.79 | 12.42 / 13.52 |
| Nano v6.2 Reader | 4.15 / 4.33 | 12.28 / 12.45 |
| Nano v6.1 Joint | 4.51 / 4.89 | 18.02 / 19.24 |
| Nano v6.2 Joint | 4.45 / 4.83 | 18.61 / 19.86 |
| DistilBERT MNLI | 15.23 / 15.95 | 44.09 / 45.92 |
| MiniLM2 NLI | 15.24 / 16.80 | 45.42 / 48.65 |

The architectures stayed the same across Nano versions. Small differences
between versions can reflect timing noise. [TypeSafe’s Jev announcement](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
reports **70–500 ms** end to end for its service. That includes network
latency and uses a different workload, so a direct speed ratio would mislead.

[Benchmark code](../experiments/latency62.py) · [Measurements](../checkpoints/nano-v6.2/latency.json)

## Scaling Joint from 17M to 68M

Both runs start from pretrained Ettin with a fresh Joint head. They share
the same examples, order, 600 updates and three seeds. The separate Nano
continuation starts from v6.2 Mixed and has substantially more prior training.

| Joint | New domains | Full tables | Negation 4/4 | M1 median / p95 | FP32 weights | Peak process RSS |
|---|---:|---:|---:|---:|---:|---:|
| 17M | 66.47% | 4.27% | 1.94% | 4.69 / 5.62 ms | 64.8 MiB | 393.6 MiB |
| 68M | 64.02% | 1.67% | 13.61% | 29.17 / 32.81 ms | 261.3 MiB | 541.2 MiB |
| Nano continuation 17M | 62.81% | 11.88% | 26.32% | 4.76 / 5.72 ms | 64.8 MiB | 389.5 MiB |

68M improved negation but lost ground on full tables at this budget.
The Nano continuation reached 68.14% on two facts and 54.77% after adding
two irrelevant facts. [Protocol, paired intervals and memory measurements](NANO_V63.md)
