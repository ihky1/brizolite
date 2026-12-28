# Ray v9.6 · Semantic Abstraction

## Locked design

Compare Ray v9.5 Hybrid and v9.6 Abstract at seeds 17/29/43. Primary
macro paired exact on 144 new synthetic instructions (devices, relative
ordinals, exceptions). Average over seeds before 5,000 paired resamples
of unordered operand groups per family. Secondary: frozen v9.5 human and
synthetic panels, exploratory implicit SCONE Tangrams commands, prior
retention, latency, confidence and abstention. Use forced predictions.
Reject promotion on >2 pp legacy macro loss or inconclusive primary gain.
The v9.5 domains have already informed development. No held-out author claim.

Parent v9.5 hybrid, 57,600 synthetic replay rows plus 6,400 sampled
SCONE Alchemy rows under [v9.5 provenance and CC BY-SA 4.0](RAY_V95.md).
16,000 new cross-domain examples from seed 96. 80,000 rows, 41,293 unique
texts, SHA256 e90bff42ea4807ddfcfa44f84b5888deb42df6c8d1292c1d4e3ef4eb8924bb02.
Two contrastive passes on the new rows and four full passes, 2,750 steps
of 128. Both arms share initialization, order and dropout seed. A single
Modal H100 job capped at 1,200 seconds, no retries. Free credits and $0 cap
confirmed. No catalog previews or external LLM outputs used for training.

The rank binding module learns four token-level scores with max pooling,
supervised by the positions mentioned before negation on new rows. These
are positions, not arbitrary entity identifiers. A learned projection
injects the four scores into the shared slots. Contrastive pretraining
matches domain pairs while excluding same-mask negatives. During joint
training a cosine penalty aligns paired latent slots. Abstract additionally
distills v9.4 parser token distributions at temperature 2 on synthetic
replay where its unconstrained program matches the target exactly. No-KD
isolates this term. The teacher is absent at inference. The v9.5 gate stays
fixed. Changes vs v9.5 include more updates. No CLI or UI promotion.

## Results

[Summary](../checkpoints/ray-v9.6/summary.json) · [Predictions](../checkpoints/ray-v9.6/predictions.json) · [Synthetic prompts](../checkpoints/ray-v9.6/prompts.json) · [Training](../checkpoints/ray-v9.6/training.json)

| Percent, three seeds | v9.5 | v9.6 KD | v9.6 no KD |
|---|---:|---:|---:|
| Primary paired exact | 1.85 | 6.02 | 13.43 |
| Primary single exact | 8.80 | 15.97 | 21.76 |
| Devices paired | 0 | 9.72 | 30.56 |
| Relative ordinals paired | 0 | 8.33 | 9.72 |
| Exceptions paired | 5.56 | 0 | 0 |
| Explicit human macro exact | 53.34 | 77.79 | 85.69 |
| Explicit human macro paired | 47.33 | 64.76 | 75.74 |
| Removal exact | 96.25 | 93.07 | 92.51 |
| Swap exact | 10.42 | 62.50 | 78.87 |
| Indirect human exact | 36.67 | 52.44 | 56.67 |
| Indirect normalized-text macro | 29.30 | 44.16 | 49.46 |
| v9.5 synthetic paired | 12.27 | 11.34 | 21.76 |
| v9.4 paired | 9.72 | 6.48 | 13.43 |
| v9.3 paired | 83.33 | 83.33 | 82.41 |
| Legacy exact | 88.69 | 88.79 | 87.00 |
| Depth 4 exact | 77.08 | 77.78 | 73.61 |

Primary gain +4.17 pp vs v9.5 [0.93, 7.87]. Adding the teacher cost 7.41 pp
vs no KD [−10.19, −4.63] while preserving 1.79 pp of legacy exact. These
intervals condition on six unordered groups per family, fixed templates
and the three seeds. Paired scores by seed were 8.33/6.94/2.78% with KD
and 8.33/16.67/15.28% without. No evidence that this teacher transfers
better semantic abstractions. Its targets cover old synthetic replay only.
This cannot predict whether a language-model teacher will work.

Primary contains 72 pairs with six balanced masks. A constant pair answer
scores 16.67%, above both v9.6 arms. Independent uniform guesses over 16
masks yield 0.39% paired. These figures are for a fixed subset of rank
questions. A constant always fails at least one of the opposite criteria.
No default promotion. Across 432 decisions, KD answered 82 selectively
(18.98% coverage, 28.05% correct), no KD 104 (24.07%, 39.42%). Direct
bit Brier 0.4941 / 0.4597 / 0.4616 in table order. Forced answer changes
between paraphrases rose from 43.52% to 54.17% with KD. Calibration of
whole masks is unmeasured.

### Diagnostic

[Binding probe](../checkpoints/ray-v9.6/binding.json): of 432 seed-prompt
trials, KD bound 317 exact pairs but failed the decision on 256 of those.
117 outputs were the exact complement of the correct set. No KD bound
319 but failed 235 of those. Equal masks after a criterion reversal
occurred 84/216 and 81/216 times respectively. These diagnostics suggest
testing an explicit polarity and scope objective. They do not prove which
internal feature caused an error.

SCONE Tangrams test (v9.5 revision) provides 178 removals and 224 swaps.
The explicit filter is solvable by ordinal extraction. The exploratory
indirect panel selects four-object scenes with left/right, last or
leftmost/rightmost expressions and removes selected history-dependent
words. 150 of 4,000 commands, 88 normalized strings, 55 single and 95
double positions. Eligibility is not a prediction. Remaining commands
are out of scope. Labels are derived from recorded actions. Some prompts
may still require context. This panel is human-written spatial language,
not an author-disjoint logical rule corpus. Its domain was already known.
No private human benchmark, general QA or Jev comparison is implied.

### Cost and reproduction

Single Modal H100 80 GB. 16,835,359 total and 2,268,447 trainable parameters
vs v9.5 16,834,331 / 2,267,419. KD optimization seconds 30.31/31.06/30.41,
teacher cache 2.45/2.38/2.06, no KD 29.78/29.47/29.63. Peak training
allocation after teacher caching 557,507,072 bytes. Workspace summary
after completion reported $0 billed. No per-job invoice.
Apple M1 FP32 one thread, seed 17, 20 warm-ups, 256 batch-one calls with
tokenization and decoding. Median/p95 ms: v9.5 2.48/3.56, KD 2.16/2.60,
no KD 2.08/2.38. One session, no speedup claim.

Use [v9.5 prerequisites](RAY_V95.md), parser v9.4 and hybrid v9.5 weights.
Keep prior checkpoints immutable. Use an empty target folder for reruns.

```sh
python -m experiments.ray96_data
python -m unittest discover -s tests -p test_ray96.py
# Verify Modal free credits and zero workspace spend cap first
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray96
mkdir -p checkpoints/ray-v9.6
cp -n runs/ray96-model/* checkpoints/ray-v9.6/
python -m experiments.ray96_eval
python -m experiments.ray96_probe
```
