# brizolite Ray Nova-12.6 · Universal Skill Routing

## Protocol before training

Seed 17. One bounded H100 in ihky1, timeout 800 s, zero retries, zero
spend cap. Reserve $1.28 against at least $1.48 remaining after metered
usage. Primary outcome is automatic top-one macro accuracy on the same
640 prompts as [Nova-12.5](RAY_V125.md), compared with its manually
selected adapters and cached Jev 1.16 probabilities. Keep identical
binary thresholds and paired 5,000 resamples. No new API calls.
Shuffle 3,200 evaluation rows together, including prior retention probes
and paraphrases. Only token IDs enter the router. No evaluation labels,
task IDs, shuffle indices or Jev outputs uploaded. This is a known
development benchmark. Report rewritten questions separately.

Five routes include the four existing task adapters and Nova-12.4
adaptive as the general fallback. Train a small token router using 10,752
previous specialist training rows plus 2,048 prior inventory histories.
Compare top-two probability mixing, escalation on low route or decision
confidence, and two single adapters trained on identical examples with
and without teacher probabilities. Test natural-language memory as an
independent state-editing module. No automatic CLI promotion.

## Blind results

[Scores](../checkpoints/ray-v12.6/summary.json) · [Predictions](../checkpoints/ray-v12.6/predictions.json) · [Data hashes](../checkpoints/ray-v12.6/data.json) · [Runtime](../checkpoints/ray-v12.6/training.json)

Counts per 160 prompts. All predictions scored. Task labels used for
evaluation and the manual diagnostic only.

| System | Bank | BoolQ | RTE | SciFact | /640 | Macro % |
|---|---:|---:|---:|---:|---:|---:|
| Jev 1.16 archived | 144 | 147 | 146 | 115 | 552 | 86.25 |
| 12.5 default general | 101 | 112 | 114 | 102 | 429 | 67.03 |
| 12.5 manual rerun | 143 | 122 | 121 | 128 | 514 | 80.31 |
| 12.6 automatic top one | 143 | 122 | 121 | 128 | 514 | 80.31 |
| Top two | 143 | 123 | 121 | 128 | 515 | 80.47 |
| Conditional top two | 143 | 123 | 121 | 128 | 515 | 80.47 |
| Single supervised | 145 | 123 | 123 | 131 | 522 | 81.56 |
| Single distilled | 140 | 119 | 126 | 127 | 512 | 80.00 |

Top one gained 13.28 pp [10.00,16.56] over general, and trailed Jev
by 5.94 pp [2.66,9.38]. The manual rerun matched 638/640 archived
decisions. Original manual score 512/640 on H100, rerun 514/640 with
different batches on H200. Both automatic and manual scores use the
same logits in this comparison. Single supervised won descriptively
but its +1.25 pp over manual has interval [−1.09,3.59]. Distillation
versus supervised −1.56 pp [−3.75,0.63]. One seed. Same overlap and
limited binary candidate tasks as 12.5. No claims of broad parity.

### What the router learned

Hashed token embeddings pool the first 44 tokens and the whole input.
The MLP predicts five skill probabilities. Top two averages two answers
with normalized route weights. Conditional mode requests a second answer
when route probability falls below .85 or the answer is within .15 of
.5 (108/640 extra passes). Accuracy calculations use cached expert
outputs. The latency test and CPU API execute selected adapters only.
Distillation mixes 60% hard BCE and 40% temperature-2 teacher BCE scaled
by temperature squared. Both single models start at Nova-12.4.

Top one chose the expected specialist 640/640 times. Four rewrites
would hit the length limit and are excluded from both sides. On 636
pairs automatic accuracy fell from 511/636 to 480/636. Only 474 routes
matched. Manual selection got 483/636 on the rewrites. The 162 routing
mistakes averaged 81.21% router confidence. Shared question templates
make original routing easy. Rewrites may shift semantics. Jev was only
scored on original inputs.

On inventory histories, original transfer and 12.2 prompts, top one
scored 551, 386 and 375 of 640 versus 551, 422 and 398 for general.
It selected general 640, zero and zero times respectively. Preserving
adapter weights does not preserve access to them on unfamiliar inputs.

### Memory and deployment

The general encoder plus a 3-way head interprets a named object's new
state as present, absent or unchanged. The existing explicit edit path
takes priority. Unrecognized phrases require one exact object name.
1,536 training examples and 96 held-out synthetic edits with new nouns
and templates yielded 90/96 correct intents and 185/192 correct binary
states across both starting values. All 32 no-change examples were
identified. This does not cover arbitrary conversational memory.
[CPU audit](../checkpoints/ray-v12.6/audit.json) reproduced 16/16 GPU
decisions in each of four modes on the same small sample.

The initial job failed on a missing label argument after fitting the
router. One authorized replacement ran with a 650 s cap. Combined
metered cost about $0.36, fully covered by credits, $0 charged. Modal
provided H200 for the H100 request. Worker stage 230.05 s, peak allocated
12.42 GB. Router 266,661 trainable parameters (1.37 s), language head
131,587 (0.77 s including features). Base 596,049,920 plus 1,278,209
per specialist, 597,594,790 including router for a single specialist.
Each single model totals 597,328,129 parameters and trained 800 steps
in 96.63 s supervised and 96.25 s distilled.

| Decision path | p50 ms | p95 ms |
|---|---:|---:|
| Top one | 37.95 | 44.71 |
| Top two | 58.09 | 62.70 |
| Conditional | 31.05 | 59.22 |
| Distilled | 28.29 | 28.85 |

Batch one, five warmups then 50 queries from the mixed stream including
retention probes. Includes swapping GPU-resident adapter weights and
excludes tokenization. Conditional path used 20 extra passes here.
Supervised latency and same-hardware manual latency unmeasured.

Run experiments.ray126_data using prior local packs, then
experiments.ray126_eval with the downloaded checkpoints. A new training
run requires a separate free budget. The research CPU API needs the
previous models and pinned Qwen base. CLI defaults stay unchanged.

```python
from experiments.ray126_runtime import Nova
ray = Nova()
print(ray.predict([("My card never arrived.", "Is this about card delivery?")]))
session = ray.session("A visa is required.", {"visa": 0, "ticket": 1})
session.update("My visa has arrived.")
print(session.world.snapshot())
```
