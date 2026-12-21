# brizolite Training Plan — Draft v0.1

> Start with the [v0.2 research proposal](V02.md) for the first experiment,
> revised coverage and isolation guarantees, and evaluation targets.

Status: operational plan, 17 Dec 2026. Fits [ARCHITECTURE.md](ARCHITECTURE.md)
(size ladder §12, evaluation discipline §11). Prices and quotas change often;
re-check before spending. Owner hardware: MacBook Air M1, 8 GB RAM, ~17 GB free
disk; student at TUKE (school email available).

## 0. Goal and shape

First useful artifact: **brizolite-Nano** (~10-20M parameters), trained on free
compute, with a sealed evaluation split and a reproducible run record. Second:
**brizolite-E** LoRA/fine-tune (150-400M). **brizolite-L** (0.4-4B) is out of
scope until E is measured.

Three rules:

- MacBook M1 is for code, small experiments, inference and evaluation — not for
  training beyond a 10-20M model on small batches.
- Labels are cheap; data quality and evaluation discipline are the bottleneck.
- One sealed `TEST` set per rung; read it once per pre-registered hypothesis
  (ARCHITECTURE §11). All iteration happens on `DEV`.

## 1. Compute: chosen options

| Option | What we get | Role in this plan | Cost |
|---|---|---|---|
| **Kaggle Notebooks** | 2x Nvidia T4 16 GB (per-card), ~30 GPU h/week, TPU v5e-8 ~20 h/week, 12 h max per session; phone verification; quota resets Sat 00:00 UTC | Primary free training for Nano and small E fine-tunes | $0 |
| **Modal Starter** | $30/month compute credits, per-second billing, no idle cost; T4 $0.54/h, L4 $0.74/h, A10 $0.99/h, A100 40GB $2.19/h, A100 80GB $2.69/h, H100 $4.29/h | Burst jobs, 400M E runs, anything Kaggle cannot fit (16 GB T4 limit); credits reset monthly | $0 (inside $30/mo) |
| **Azure for Students** | $100 credit, no credit card, school email, renews yearly while student; GPU quota usually needs a request | War chest for A100/H100 runs (E full tune, L if ever) | $0 |
| **Google Cloud trial** (optional) | $300 for 90 days, new accounts, card for verification, GPU quota request | Backup for a large one-off run | $0 (inside trial) |
| **Colab free** | T4 16 GB when available, 12 h max, idle disconnects, unpublished limits | Backup and quick notebooks only | $0 |
| **RunPod / Vast.ai** (fallback) | Community RTX 4090 ~$0.34/h (RunPod); Vast 3090 median ~$0.24/h, range wider | If credits run out; short jobs | ~$1-10 per run |
| **HF Jobs** (fallback) | T4 $0.40/h, L4 $0.80/h, A100 80GB $2.50/h; needs positive credit balance | Only if already using HF credits | pay per minute |
| **HF ZeroGPU** | 5 GPU-min/day free, RTX Pro 6000 Blackwell slice, Spaces only | Hosting a demo, not training | $0 |
| **Lightning AI / Paperspace** | Lightning dropped free GPU credits 14 Dec 2026 (CPU Studio only); Paperspace free M4000 is legacy | Not used | — |

Monthly capacity if we stack Kaggle + Modal + Azure: ~120 h T4x2 + 40 h L4 (or
14 h A100 40GB) + a $100 one-off. That is far more than Nano and E need.

## 2. Teacher models through the existing OpenCode Go subscription

OpenCode Go is a provider in OpenCode; its API is reachable at
`https://opencode.ai/inference/go/...` with the subscriber's Console API key
(`Authorization: Bearer $OPENCODE_API_KEY`; create the key in Console, never
commit it). Go includes three useful teacher families.

### 2.1 Decision models — the preferred bulk teacher

Explicitly script-friendly: the docs say decision requests need no
`x-opencode-session`, "so any client, such as a script, can call them with your
Go key".

| Model ID | Role | Price | Monthly limit on Go |
|---|---|---|---|
| `jev-1.14` | Reference System One teacher; same contract as brizolite (state + typed questions -> probability per option) | $0.042/1M input, output free | $10 list-price usage (~238M input tokens/month) |
| `gemini-decision-1` / `gemini-decision-2` | Second teacher for agreement/ensembling; multimodal (text, image, audio, video, PDF) | $0.10/1M input | $10 |
| `gpt-6-luna-decision` | Third teacher, up to 1M context (input $0.10/1M up to 272k tokens, $0.20 beyond) | $0.10/1M | $10 |

Endpoint (System One shape):

```sh
curl -s https://opencode.ai/inference/go/systemone/v1/systemone \
  -H "Authorization: Bearer $OPENCODE_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "jev-1.14",
    "state": "Charged twice for invoice #4411; customer threatens to cancel.",
    "questions": {
      "queue": {"type": "choice", "instructions": "Which team?",
                "criteria": {"billing": "payments and refunds", "technical": "bugs", "other": "else"}},
      "urgent": {"type": "noul", "instructions": "Needs urgent attention?"}
    }
  }'
```

Go rules that matter: decision and embedding models share a monthly limit equal
to what you pay at list price ($10 on Go, $40 on Go Plus); the general Go
limits (5-hour window = 20% of the monthly allowance, weekly = 50%) also apply.
That still leaves tens of millions of input tokens per window at Jev prices.
Store the raw response and the normalized probability target for each question.

**How to use:** call Jev 1.14 on a large pool of unlabeled states + our typed
questions and take its probabilities as soft targets (acceptance checks in
section 4). Gemini Decision 1/2 and GPT-6 Luna Decision are the agreement /
disagreement teachers and the tie-breakers on hard cases.

### 2.2 DeepSeek V4.1 Flash 1214 ("my model") — content and hard cases, not bulk probabilities

- Model ID `deepseek-v4.1-flash` (fast variant `deepseek-v4.1-flash-fast`, 2x
  price and 1/5 the limit). Chat-completions endpoint:
  `https://opencode.ai/inference/go/openai/v1`.
- Cost $0.15/1M input, $0.60/1M output; 1M context; reasoning effort low/high/
  max; structured output; open weights. Go metadata: monthly usage limit $100
  ($200 on Go Plus), 0-day retention, does not train on requests.
- **Best use:** generate synthetic states, question wording, criteria sets and
  hard-case labels; audit ambiguity of generated items; act as the "hard"
  teacher where the decision models disagree. Do not use it for mass
  probability extraction — decision models are 3-4x cheaper per input token,
  return full distributions directly and are explicitly allowed for scripts.
- **Traffic caveat:** Go docs say Go is designed for OpenCode and coding agents
  that produce similar requests, with abuse monitoring; custom clients should
  identify themselves and send `x-opencode-session` per conversation. Bulk
  non-agent chat traffic risks throttling or an abuse flag. If used in scripts,
  use a low call volume with own user agent + session header; preferably drive
  it through OpenCode/agent sessions.
- Workspace privacy: check Settings > Privacy. In particular DeepSeek V4.1
  Flash may require selecting Global under Regions; paid endpoints that train
  on request data are blocked by default.

### 2.3 Free chat models through Go — not for automated bulk

The free models (`iceman-contributor-free`, `beam-contributor`,
`subq-savant-1.4-free`) cost $0, but:

- Console docs: free-tier chat models are only available from **within
  OpenCode**; other clients get HTTP 403 even with a key. They are not a
  scriptable batch teacher.
- `iceman-contributor-free` and `beam-contributor`: `training: true`, not ZDR.
  Never send private data; use only public/synthetic prompts. `beam-contributor`
  has region limits.
- `subq-savant-1.4-free`: `training: false`, not ZDR, beta, 4M context.

Use free models inside OpenCode for brainstorming and generating public-domain
synthetic ideas; do not build the data pipeline on them.

## 3. Data pipeline

```
public tasks (public train splits, licences checked)
        +
states / questions / criteria generated by teacher mix (decision models +
DeepSeek V4.1 Flash for content, OpenCode free models inside OpenCode for ideas)
        -> programmatic checks (labels derived by code where policy exists)
        -> teacher soft labels via Jev 1.14 (+ Gemini Decision / GPT-6 Luna Decision for agreement)
        -> acceptance filter -> train / DEV / TEST JSONL
```

- **Schema per row:** `id`, `source`, `template_version`, `state`, `questions`
  (our API shape: noul / choice / score, criteria), `target`: hard label and/or
  full probability distribution, `teacher_meta` (model, timestamp, raw response
  hash), `split`. Render the prompt for the student with our own serialization
  (definition-only option blocks, no semantic labels in prompt).
- **Acceptance filter for teacher labels:** keep a label when the teacher's top
  option matches the underlying gold label under two independently shuffled
  option orders (Jeva-style); blend original and teacher targets 7:3 only where
  both exist. Log rejected rows.
- **Synthetic content:** specification first (rules -> labels), text generated
  from the specification; never derive the label from the generated text after
  the fact. Run a frontier-LLM ambiguity audit on a sample.
- **Hygiene:** remove exact and near duplicates (13-word shingles >= 50%)
  against all evaluation sets; split families/templates, not just rows; keep
  unseen templates for `TEST`; respect licences (no non-commercial data in
  released weights). See ARCHITECTURE §4.
- **Sizes for first runs:** ~20-50k examples (Nano), 100-300k later (E), 3k-10k
  sealed TEST. Start by labelling 200 examples end-to-end and inspecting them.
- **Storage:** JSONL gzip on HF Hub (private dataset during build, public
  release when clean); secrets only in env vars / Modal secrets / Kaggle
  Secrets; never in the repo.

Teacher budget example: 20k states averaging ~200 input tokens + ~60 question
tokens = ~5.2M input tokens at `jev-1.14` -> about $0.22 of the $10 monthly
decision allowance. Even 500k rows (~130M tokens) fit in one month at list
price, provided the 5-hour/weekly windows are respected.

## 4. Rungs

### 4.1 brizolite-Nano (first, 10-20M)

- Backbone: Ettin-17M or ELECTRA-small 12-layer width 256 (or our prefix-tree
  mask on Ettin-17M with a tiny head; keep the set head off or minimal at this
  size).
- Context: 128-512 tokens. Question isolation mandatory; option order
  invariance by construction.
- Losses: CE + Brier; coverage BCE only if open-set data exists. No RL.
- Data: 20-50k rows across 3-8 declared task families (e.g. intent/queue,
  urgency score, yes/no policies, extraction-ish spans only if needed).
- Training: Kaggle T4x2 (fp16, batch 32-64, a few epochs) or Modal T4/L4;
  expect minutes to a couple of hours per run. Export ONNX (int8 lookup,
  4-bit later).
- Exit check: DEV accuracy clearly above TF-IDF/logreg baseline inside the
  envelope; ECE per bucket <= 0.05; 0 permutation flips; isolation test passes;
  accepted into `main` only after `TEST` read once.

### 4.2 brizolite-E (second, 150-400M)

- Step 1 (on the M1): extract frozen features from ModernBERT-base or
  Ettin-reranker-150M/400M and train linear/set/coverage heads; cheap way to
  find out whether a domain is learnable and to fit calibration.
- Step 2: LoRA (rank 16-64, attention+MLP projections) on Kaggle T4x2 (16 GB,
  seq <= 512 with gradient checkpointing) or Modal L4/A10G (24 GB), or full
  fine-tune on Modal A100 40GB (13.7 h included monthly) / Azure $100.
- Recipe: curriculum from ARCHITECTURE §4 (heads -> format -> description
  reading -> domain -> refit heads); temperature per (type, K-bucket); soft
  labels accepted by the filter.
- Exit check: beats Nano on the same DEV with the same data budget; ablations
  1-8 from ARCHITECTURE §7 recorded with seeds and intervals.

### 4.3 brizolite-L (only after E, 0.4-4B)

- Use GLiDE-style distillation from a reasoning teacher into a Qwen-hybrid
  student if and only if E plateaus. Needs A100 80GB / H100-class hardware:
  Azure $100, GCP $300, or RunPod/Vast ~$0.3-0.9/h for 0.4-0.8B.
- Not in the first month's plan.

## 5. Six-week schedule (part-time)

| Week | Work | Compute | Spend |
|---|---|---|---|
| 0 (1-2 days) | Create Console API key; smoke-test `jev-1.14`, `gemini-decision-1`, `deepseek-v4.1-flash` on 20 hand-written requests; verify quota/limits; check data licences | MacBook + Go API | $0 (inside Go) |
| 1 | M0 harness: request format, prefix-tree mask, prompt renderer, metrics, TypedBench-style generator, permutation/isolation tests | MacBook | $0 |
| 2 | Label 5-10k public/synthetic rows with `jev-1.14` (+ agreement sample with Gemini Decision); build DEV/TEST splits; run TF-IDF and fitted-head baselines | MacBook + Go API | $0 |
| 3 | Train Nano baseline on Kaggle T4x2; iterate on DEV; calibrate; export ONNX | Kaggle | $0 |
| 4 | Scale data to 30-50k; second teacher for hard cases (`gpt-6-luna-decision` or DeepSeek for content); Nano ablation ladder | Kaggle + Modal | $0 (credits) |
| 5 | E frozen features + linear heads on M1; then LoRA on Kaggle/Modal; compare with Nano | Kaggle + Modal/Azure | $0 |
| 6 | Pre-register confirmatory run; read `TEST` once; write model cards; publish Nano to HF/Spaces (ZeroGPU demo optional); decide whether E/L needs Azure credits | Kaggle/Modal | $0 |

## 6. Guardrails and gotchas

- **ToS of Go:** bulk scripted traffic is for decision/embedding models. Chat
  models through Go should look like normal OpenCode/agent traffic; do not
  hammer `deepseek-v4.1-flash` from a plain batch script, and never use free
  chat models from scripts (403) or send private data to models with
  `training: true`.
- **No secrets in git or logs**; redact Authorization headers from artifacts.
- **Checkpoint safety:** Kaggle/Colab sessions die without warning — save after
  every epoch to HF Hub or Kaggle Datasets; keep the run config and seed.
- **Quotas change:** Lightning/DigitalOcean offers already changed in Dec 2026;
  re-check Modal/Kaggle/Azure before a large sprint. Azure/GCP GPU quota
  approval can take days — request early if E needs A100.
- **Do not train on `TEST` data or leaderboard items**; never pick checkpoints
  by test score (ARCHITECTURE §11).
- **Attribution and licences:** record source, licence and teacher model for
  every dataset; keep public/synthetic-only data for released weights.
