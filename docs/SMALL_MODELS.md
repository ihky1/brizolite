# Small models for brizolite

Use [Nova-17](RAY_V17.md) for the measured student experiment. This short list separates decision specialists from general starting checkpoints. A model's name can omit embeddings, multimodal weights or inactive components. The [catalog](../checkpoints/ray-v17/catalog.json) records repository revisions and Hugging Face safetensors element counts. They describe stored tensors. Runtime memory, active parameters and training memory are separate measurements.

## Decision specialists

[Recomputed snapshot](../checkpoints/ray-v17/shortlist.json) from [public S1MB results](https://huggingface.co/datasets/hotchpotch/s1mb-result/tree/f30d776d891811c555a5546fb96acc3d791a7826). The [filter](../experiments/ray17_catalog.py) retained 131 entries with reported total size up to 5 billion and ten complete eligible tasks. Choice is accuracy on six tasks. Lower errors are better for both Noul and Score, each measured on just two tasks. Equal weights within each group. This is a task-specific comparison, far narrower than the official leaderboard. Hardware and rendering vary. No combined score.

| Model | Reported B | Choice ↑ | Noul Brier ↓ | Score MAE ↓ | Why test it |
|---|---:|---:|---:|---:|---|
| [KnowLine Gen5.5](https://huggingface.co/PelaAI/KnowLine-4B-Gen5.5) | 4.66 | 91.50% | .138 | .082 | Strong choice teacher, repeated input |
| [PPLX Flash 1.2](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.2) | 4.54 | 89.67% | .089 | .093 | Alternative for decisions with few options |
| [PPLX Flash 1.3](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3) | 4.54 | 87.67% | .079 | .080 | Best Score error in this slice, promising for graded decisions |
| [D3 Mini](https://huggingface.co/vllm-sr/d3-mini) | 4.54 | 86.67% | .103 | .081 | Independent reference at similar size |
| [D3 Nano](https://huggingface.co/vllm-sr/d3-nano) | 2.21 | 82.33% | .187 | .117 | Best Choice under 2.5B on these tasks |
| [D3 Lite](https://huggingface.co/vllm-sr/d3-lite) | 0.85 | 79.17% | .226 | .165 | Sub-billion local baseline |
| [Bekko 400M](https://huggingface.co/hotchpotch/bekko-system-one-v0-400m) | 0.39 | 81.67% | .043 | .166 | Shared-prefix encoder design to study |

KnowLine declares exposure to four related source families, including Patent Similarity. Bekko declares seven, including both Noul sources. Its authors explicitly flag generalization limitations and an unresolved weight license. Study its architecture and avoid reusing those weights pending permission. Absence of a declaration does not prove a clean holdout. Check the exact license and upstream data before product use.

## Starting checkpoints

| Candidate | Stored B | Practical experiment |
|---|---:|---|
| [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) | 4.66 | Current base. Shares the teacher's tokenizer and supports a later vision branch. Nova-17 only measures text. |
| [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) / [0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) | 2.27 / 0.87 | Reduce memory and keep the family fixed. Start with frozen letter scoring and compare to D3 Nano or Lite. |
| [Granite 4.2 3B](https://huggingface.co/ibm-granite/granite-4.2-3b) | 3.66 | Independent text baseline for the same typed scoring path. |
| [Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) | 4.17 | General reasoning challenger. Check no-generation letter accuracy before investing in training. |
| [K2 Horizon 3.7B](https://huggingface.co/IFM/K2-Horizon-3.7B) | 5.06 | The name excludes embeddings and output head. Include these in memory budgets. |
| [Gemma 4 E2B](https://huggingface.co/google/gemma-4-E2B-it) | 5.12 | Candidate for multimodal evaluation. Effective size understates storage. |
| [Nemotron 3 Nano 4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16) | 3.97 | Compare hybrid architecture latency. Review NVIDIA's separate license first. |

The first six rows list Apache 2.0 models per their cards. [Artificial Analysis](https://artificialanalysis.ai/models/open-source/tiny) places Nanbeige and K2 high on general evaluations. That does not predict one-pass decision performance. For a first controlled test use the same examples, each model's supported chat template, valid-token check, held-out temperature, no generated reasoning and measured peak memory. A 4-bit checkpoint for local inference does not give a training-memory estimate.

## Recommendation

Keep the Qwen3.5-4B reference stable. Test PPLX Flash 1.3 as a second teacher for probability and rubric tasks, with KnowLine as the choice control. Before scaling, compare against D3 Nano and a frozen Qwen3.5-2B using fresh tasks with unrelated sources. Include confidence and p95 on the target device. Use test sets only for evaluation.
