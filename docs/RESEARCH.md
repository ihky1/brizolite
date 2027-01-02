# brizolite research

[Ray](#ray) · [Prism](#prism) · [Shared studies](#shared-studies) · [Model files and measurements](../checkpoints/)

Each report describes the question, what we tried, where the model succeeded and where it failed. The [getting started guide](GETTING_STARTED.md) covers the models available in the app and command line.

## Ray

Ray studies how a model chooses an answer when the facts, wording or rules change.

| Focus | Reports |
|---|---|
| Native decisions | [Pulsar-18.4 Robust semantic execution](RAY_V184.md) · [Pulsar-18.3 Semantic action understanding](RAY_V183.md) · [Pulsar-18.2 Neural grounding](RAY_V182.md) · [Pulsar-18.1 Latent world reasoning](RAY_V181.md) · [Pulsar-18 Native decision architecture](RAY_V18.md) |
| Scaling and adaptation | [17.1 Deep decision transfer](RAY_V171.md) · [17 Decision architecture](RAY_V17.md) · [Small model guide](SMALL_MODELS.md) · [16.2 Adaptive fine-tuning](RAY_V162.md) · [16.1 Knowledge preservation](RAY_V161.md) · [16 Scaling study](RAY_V16.md) |
| Choosing how to answer | [15.3 Semantic routing](RAY_V153.md) · [15.2 Semantic preservation](RAY_V152.md) · [15.1 Hypotheses](RAY_V151.md) · [15 Foundation training](RAY_V15.md) |
| Comparing possible answers | [14.5 Bias](RAY_V145.md) · [14.4 Shared representation](RAY_V144.md) · [14.3 Knowledge preservation](RAY_V143.md) · [14.2 Distillation](RAY_V142.md) · [14.1 Criteria](RAY_V141.md) · [14 Decisions](RAY_V14.md) |
| Reasoning and memory | [13 Factorization](RAY_V13.md) · [12.7 Invariance](RAY_V127.md) · [12.6 Routing](RAY_V126.md) · [12.5 Persistent state](RAY_V125.md) · [12.4 Adaptation](RAY_V124.md) · [12.3 Causality](RAY_V123.md) |
| Moving to Nova | [12.2 Abstraction](RAY_V122.md) · [12.1 Alignment](RAY_V121.md) · [12 Qwen](RAY_V12.md) |
| Knowledge and language | [11.1 Relations](RAY_V111.md) · [11 Knowledge transfer](RAY_V11.md) · [10.4 Contrast](RAY_V104.md) · [10.3 Multilingual backbone](RAY_V103.md) · [10.2 Distillation](RAY_V102.md) · [10.1 Judgment](RAY_V101.md) · [10 Architecture](RAY_V10.md) |
| Scaling and abstraction | [9.8](RAY_V98.md) · [9.7](RAY_V97.md) · [9.6](RAY_V96.md) · [9.5](RAY_V95.md) · [9.4](RAY_V94.md) |
| Understanding rules | [9.3](RAY_V93.md) · [9.2](RAY_V92.md) · [9.1](RAY_V91.md) · [9](RAY_V9.md) · [8.4](RAY_V84.md) |
| Transferring skills | [8.3](RAY_V83.md) · [8.2](RAY_V82.md) · [8.1](RAY_V81.md) · [8](RAY_V8.md) · [7](NANO_V7.md) |
| Early Nano models | [6.6](NANO_V66.md) · [6.5](NANO_V65.md) · [6.4](NANO_V64.md) · [6.3](NANO_V63.md) · [6.2](NANO_V62.md) · [6.1](NANO_V61.md) · [6](NANO_V6.md) |
| Architecture and data | [5.1](NANO_V51.md) · [5](NANO_V5.md) · [4.1](NANO_V41.md) · [4](NANO_V4.md) · [3](NANO_V3.md) · [2](NANO_V2.md) · [Pilot](PILOT.md) |

## Prism

Prism studies how to predict what changes after an action and what should stay the same.

| Focus | Reports |
|---|---|
| Checking predictions | [0.11 with Ray](RAY_V104.md) · [0.10 Verification](PRISM_V010.md) · [0.9 Correction](PRISM_V09.md) |
| Connecting language to objects | [0.8 Grounding](PRISM_V08.md) · [0.7 Object binding](PRISM_V07.md) · [0.6 Abstraction](PRISM_V06.md) |
| Learning from changes | [0.5 Multiple actions](PRISM_V05.md) · [0.4 Replay](PRISM_V04.md) · [0.3 Pretraining](PRISM_V03.md) · [0.2 Orders](JEPA_V02.md) · [Pilot](JEPA_PILOT.md) |

## Shared studies

- [Ray and Prism together](RAY_PRISM.md) · [Distillation](DISTILLATION.md)
- [Historical Nano comparisons and response time](NANO_COMPARISONS.md) · [Native inference](NATIVE.md) · [Training devices](NANO_V51_DEVICES.md)
- [Ray data](RAY_CORPORA.md) · [Prism data](PRISM_DATA.md) · [Benchmark conventions](BENCHMARKS.md) · [Versioning](VERSIONING.md)
- [Original idea](IDEA.md) · [Architecture](ARCHITECTURE.md) · [Training plan](TRAINING.md) · [Paper notes](PAPERS.md)
