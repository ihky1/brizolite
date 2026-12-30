<p align="center">
  <img src="brand/readme.svg" width="49%" alt="brizolite Nano · 17M · System 1. One pass. Many answers."><img src="brand/stone-dark.png" width="49%" alt="A floating violet crystal refracting a lime beam">
</p>

<p align="center">
  <a href="#cli">CLI</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="docs/ROADMAP.md">Roadmap</a> ·
  <a href="#how-nano-compares-with-other-system-1-approaches">Comparison</a> ·
  <a href="#experiments">Experiments</a> ·
  <a href="docs/CONCEPTS.uk.md">Українською</a> ·
  <a href="brand/brizolite-kit.zip">Brand kit</a>
</p>

**[brizolite Ray Nano-9.7](https://github.com/ihky1/brizolite/releases/tag/ray-nano-9.7)** · Latest 17M research release. Nano development is paused while Ray moves to Core (68M). [Naming](docs/VERSIONING.md)

**brizolite** is a small System 1 model for typed judgments. Give it text, a question and a set of possible answers. It scores every option in one forward pass. Your code decides what to do with the probabilities.

> *“Please do not refund me. Send me a replacement.”*

| Ask about the same message | Type | Expected answer |
|---|---|---|
| Does the sender mention a refund? | `noul` | Yes |
| Does the sender request a refund? | `noul` | No |
| Which action is requested? | `choice` | Replace |
| How urgent is it under a deadline-based rubric? | `score` | No deadline stated |

The hard part is changing the answer when the **criterion** changes. Our benchmark scores both questions in a pair together, so a model cannot pass by recognizing the topic alone.

## Playground

Run `.venv/bin/python -m playground` from the repository root and open [Playground](http://127.0.0.1:8766/). Use `--port 8767` for another local port. Requires local Ettin, Ray v9 Executor and v9.2 and v9.3 Parsers seed 17, and the Prism v0.7–0.10 inference checkpoints. The first request loads the models.

Race uses Ray v9.3 to parse the finish rule. The game maps predicted places to racers. Detective and Your text use local `checkpoints/ray-v8.3/ray-17.safetensors` for binary questions and passage ranking. Checkup runs eight fixed examples without the game aliases. Scores are illustrative. Timings exclude loading and HTTP. User text stays on localhost.

Pick a vial and a volume rank. Try `finish first or third`. Prism predicts each legal pour or drain. Ray decodes the English rule, and the app checks it against predicted ranks. The first matching action is highlighted, preferring pours. Ties in volume favor earlier letters. The simulator executes your choice independently. Compare the result, undo, or try another chamber. Best move counts for the six original goals stay in your browser.

The English and Ukrainian interfaces share the same English rule input. Phrases compares v9.2 and v9.3 directly on two English rules. Vials uses v9.3 without phrase substitution. Inspect the decoded ranks before playing. This is a one-step ranking game, and both models can make mistakes.

## Ray and Prism

**Ray** continues Nano’s decision models. **Prism** explores state prediction with JEPA, supervised action models and learned verification. [Ray + Prism](docs/RAY_PRISM.md) trains Nano with both objectives and keeps the same 17M model at inference.

On four held-out order actions, Ray reached 65.15% accuracy and Ray + Prism reached 64.67%. With reworded requests they reached 67.84% and 67.97%. Both took about 4.9 ms per request on one Mac CPU thread. We found no consistent advantage from the auxiliary objective across three seeds. [Weights and measurements](checkpoints/ray-prism/)

### brizolite Ray Nova-15.2 · Semantic Preservation

On 320 new public decisions the learned router scored **75.31%**, Nova-15
Direct **75.63%** and Jev **86.56%**. The disagreement filter blocked
124 valid corrections on the synthetic role-swap test. The CLI stays unchanged.
[Study](docs/RAY_V152.md) · [Weights and results](checkpoints/ray-v15.2/)

### brizolite Ray Nova-15.1 · Hypothesis Learning

On 320 synthetic decisions with changed facts and wording, independent
claim scoring reached **89.38%** versus 61.88% for Nova-15 Direct. Across
1,920 public choices it fell to **60.36%** versus 64.32% for Nova-15 Direct
and 85.94% for Jev. The CLI stays unchanged.
[Study](docs/RAY_V151.md) · [Weights and results](checkpoints/ray-v15.1/)

### brizolite Ray Nova-15 · Foundation Decision Training

On 320 fresh decisions, checking each answer independently tied Nova-14.5 at
**72.50%**. Direct choice reached **76.25%** versus Jev’s **87.19%**.
On 1,600 earlier decisions direct choice scored 61.94% versus 62.25% for
Nova-14.5. The research checkpoint leaves the CLI unchanged.
[Study](docs/RAY_V15.md) · [Weights and results](checkpoints/ray-v15/)

### brizolite Ray Nova-14.5 · Bias-Free Decision Learning

On 320 additional examples, reversing option order changed 95 decisions
after calibration versus 134 for Nova-14.4. Accuracy reached **55.31%**
versus 53.44% for Nova-14.4 and 82.19% for Jev. Binary bias persists.
[Study](docs/RAY_V145.md) · [Weights and results](checkpoints/ray-v14.5/)

### brizolite Ray Nova-14.4 · Unified Decision Representation

Across 960 historical decisions, Nova-12 LoRA reached 46.56%, Nova-14.3
60.94% and Nova-14.4 **65.52%**. On 320 new examples Nova-14.4 reached
54.38%, unmodified Qwen3-0.6B 46.56% and Jev 83.75%. Reading the older
14.3 adapter through the same letter interface already recovered 52.19%.
[Matched study](docs/RAY_V144.md) · [Weights and results](checkpoints/ray-v14.4/)

### brizolite Ray Nova-14.3 · Knowledge Preservation

Direct LoRA distillation and replay preserved **67.66%** across 640 earlier
decisions versus 67.03% for Single and 61.72% for Nova-14.2. New-task
accuracy reached 48.44% versus Jev’s 83.75%. The matched control without
parent KL tied on transfer. No CLI change.
[Study](docs/RAY_V143.md) · [Weights and results](checkpoints/ray-v14.3/)

### brizolite Ray Nova-14.2 · Semantic Decision Distillation

A Qwen3-4B teacher and a candidate comparison head brought frozen
Nova-14.1 Single from 60.94% to **62.50%** on 320 new decisions.
Jev reached 84.38%. Accuracy on the previous panel fell from 72.50%
to 60.94%. Single remains the research reference.
[Study](docs/RAY_V142.md) · [Weights and results](checkpoints/ray-v14.2/)

### brizolite Ray Nova-14.1 · Criterion and candidate interaction

On 320 new public decisions across news, entity types, question classification
and passage selection, combined reached **70.31%**, Nova-14 reached 72.19%
and Jev 1.16 reached 94.38%. Showing every option inside each candidate
prompt did not improve transfer. Research only.
[Study](docs/RAY_V141.md) · [Weights and results](checkpoints/ray-v14.1/)

### brizolite Ray Nova-14 · Universal Decision Foundation

One Qwen3-0.6B scorer handles standalone questions and variable option sets.
On 670 decisions across eight held families, relative training reached **26.88%**
macro accuracy, versus 27.46% for the parent and 28.42% for uniform choice.
The familiar binary panel still reached 81.56%. Research only.
[Study](docs/RAY_V14.md) · [Weights and results](checkpoints/ray-v14/)

### brizolite Ray Nova-13 · Factorized Semantic Reasoning

The hybrid solved **14/160** complete groups on fresh public contexts,
versus 36 for Nova-12.7 and 120 for Jev 1.16. Supplying the correct
question polarity did not recover accuracy. Research branch only.
[Study and diagnostics](docs/RAY_V13.md) · [Weights and results](checkpoints/ray-v13/)

### brizolite Ray Nova-12.7 · Semantic Invariance

On 640 fresh questions including reversed meanings, Nova-12.7 and
Nova-12.6 each scored **408/640**. Augmentation alone scored 421 and
Jev 1.16 scored 565. An earlier Prism training comparison was inconclusive.
[Study](docs/RAY_V127.md) · [Weights and results](checkpoints/ray-v12.7/)

### brizolite Ray Nova-12.6 · Universal Skill Routing

Automatic routing matched manual selection at **514/640** on shuffled
public prompts. One supervised adapter scored 522 and Jev 1.16 scored 552.
Rewriting the questions cut route accuracy to 474/636.
[Study and usage](docs/RAY_V126.md) · [Weights and results](checkpoints/ray-v12.6/)

### brizolite Ray Nova-12.5 · Persistent World State

Four explicitly selected adapters reached **80.00%** on 640 balanced
public benchmark decisions, versus 67.03% for Nova-12.4 and 86.25% for
Jev 1.16. The separate session memory reproduced 640/640 synthetic
inventory states under a limited command grammar.
[Study and usage](docs/RAY_V125.md) · [Weights and results](checkpoints/ray-v12.5/)

### brizolite Ray Nova-12.4 · Adaptive World Reasoning

On 640 new text histories Ray answered **554** correctly, up from
384 for Nova-12.3 joint. Jev 1.16 answered 632. The learned gate invoked
Prism 635 times. Five-panel macro fell from 55.19 to 52.28.
[Study](docs/RAY_V124.md) · [Weights and results](checkpoints/ray-v12.4/)

### brizolite Ray Nova-12.3 · Causal World Reasoning

With each outcome described, Ray solved **356/384** five-state groups
against 110 for Nova-12.1. From the initial state alone, Prism forecast
74.35% of future decisions versus 64.84% for copying. Nine of twelve
held-out rules were permutations of known rules. Five-panel transfer
remains below Nova-12.1. [Study](docs/RAY_V123.md) · [Weights and results](checkpoints/ray-v12.3/)

### brizolite Ray Nova-12.2 · Abstract Generalization

After one million examples, Ray with a training-only Prism predictor
solved 4/160 new groups, Ray alone 3 and Nova-12.1 **20**. Prism improved
the five-panel macro over the matched control by 1.12 points. Keep Nova-12.1
for consistent decisions. [Study](docs/RAY_V122.md) · [Adapters and results](checkpoints/ray-v12.2/)

### brizolite Ray Nova-12.1 · Decision Alignment

Qwen3-0.6B with pairwise training and LoRA across 28 layers solved
**67/160 complete groups** against Nova-12's 0 and Jev 1.16's 160.
Three templates account for 59 wins. Five-panel macro rose from 44.84
(Nova-12 partial) to 56.47. Research checkpoint only.

[Study](docs/RAY_V121.md) · [Weights](checkpoints/ray-v12.1/) · [Results](checkpoints/ray-v12.1/summary.json)

### brizolite Ray Nova-12 · Foundation Transfer

Qwen3-0.6B before training and three matched adaptations solved **0/160**
complete contrast groups. Core-11.1 solved 11 and Jev 1.16 solved 160.
Updating two blocks improved individual accuracy to 52.34%, but five-panel
macro fell from 47.14 to 44.84. Experimental only. CLI and [Inspector](inspector/)
defaults remain unchanged.

[Study](docs/RAY_V12.md) · [Deltas](checkpoints/ray-v12/) · [Results](checkpoints/ray-v12/summary.json)

### brizolite Ray Core-11.1 · Relational Reasoning

The full relational head solved 11/160 fact × question groups versus
0 for Core-11 Direct. Removing new teacher targets gave 25/160, including
17 on a single template. Jev 1.16 solved 160/160 on identical inputs.
Five-panel macro was 55.66 versus 55.85 for the parent. The plain MLP
reached 57.99 but solved just one complete group. No default changes.

[Study](docs/RAY_V111.md) · [Weights](checkpoints/ray-v11.1/) · [Direct comparison](checkpoints/ray-v11.1/transfer.json)

### brizolite Ray Core-11 · Knowledge Transfer

One E5 pass with an optional 102,561-parameter recurrent correction.
Full tuning moved the five-panel macro from 53.29 to 55.52 with refinement
and 55.85 with direct scoring. The gain did not generalize to the new test.
On 160 unseen fact × question groups, partial tuning solved **5/160**,
full tuning and Core-10.4 solved **0/160**. Both Core-11 variants solved
6/48 archived contrast pairs versus 46 for Jev 1.14. Single-answer accuracy
on that comparison declined. Experimental only. CLI and [Inspector](inspector/)
defaults remain unchanged.

[Research report](docs/RAY_V11.md) · [Weights](checkpoints/ray-v11/) · [Transfer](checkpoints/ray-v11/holdout.json) · [Jev comparison](checkpoints/ray-v11/jev.json)

### brizolite Ray Core-10.4 · Semantic Contrast

Both continuations solved 4/48 multilingual pairs, up from 2/48 for Core-10.3.
Jev 1.14 solved 46/48. On fresh combinations of familiar templates both
Ray variants solved about 90% of pairs. **Prism Nano-0.11** alignment
reduced plan selection from 32.97% to 31.69% against simulator supervision.
Experimental weights only. CLI and Inspector defaults are unchanged.

[Study](docs/RAY_V104.md) · [Ray arms](checkpoints/ray-v10.4/) · [Prism dynamics](checkpoints/prism-v0.11/) · [Contrast scores](checkpoints/ray-v10.4/jev.json)

### brizolite Ray Core-10.3 · Unified Multilingual Backbone

One E5 encoder serves judgment, rules, ranking and actions. Median binary latency
fell from 33.97 to 12.97 ms against Core-10 on CPU. Five-panel transfer went
from 54.35 to 52.74 and Prism plan selection fell from 53.97% to 34.47%.
Experimental only. On 48 synthetic contrast pairs Ray solved both sides of
2 pairs, versus 46 for Jev 1.14 and 45 for Jev 1.16.

[Study](docs/RAY_V103.md) · [Weights](checkpoints/ray-v10.3/) · [Evaluation](checkpoints/ray-v10.3/summary.json) · [Jev comparison](checkpoints/ray-v10.3/jev.json)

### brizolite Ray Core-10.2 · Decision Distillation

The E5-only judgment route matches Jev on **74/158** private Yesman queries at 10.01 ms median, compared with **70/158** at 41.52 ms for E5 + Ettin. Both fail the strict cost and time pairs on held-out wording. The E5 route does not replace the original ranking, rules or action routes.

[Study](docs/RAY_V102.md) · [Deltas](checkpoints/ray-v10.2/) · [Results](checkpoints/ray-v10.2/yesman.json) · [Counterfactual tests](checkpoints/ray-v10.2/contrast.json)

### brizolite Ray Core-10.1 · Human Judgment

An experimental multilingual decision branch combines frozen Core-10 with E5 small (186.66M total). Agreement with archived Jev verdicts moved from 45 to 51 of 158, below the constant No baseline of 59. Translation gaps narrowed, but 106 verdicts fell into Maybe. The CLI remains unchanged.

[Study](docs/RAY_V101.md) · [Delta and metrics](checkpoints/ray-v10.1/) · [Evaluation](checkpoints/ray-v10.1/yesman.json)

### brizolite Ray Core-10 · Universal Decision Architecture

The 68M research model scores variable candidate lists, classifies text pairs, reranks passages and retains the structured rule decoder. With seed 17 the five-task index rose from **42.16 to 54.35**. Action selection and ranking drove the gain. BM25 still leads on SciFact and separate Prism still leads on state prediction. CLI defaults are unchanged.

[Study](docs/RAY_V10.md) · [Weights and results](checkpoints/ray-v10/) · [Research console](experiments/ray10_demo.py) · [Prism comparison](checkpoints/ray-v10/plans.json)

### brizolite Ray Core-9.8 · Language Transfer

This 68M experiment improves RTE from 47.65% to 57.40% and plan selection with the original Prism binder from 52.25% to 56.30%. Paired rule transfer falls from 22.99% to 20.68% versus the 9.7 base parent. The CLI remains unchanged.

[Study](docs/RAY_V98.md) · [Weights](checkpoints/ray-v9.8/) · [Scores](checkpoints/ray-v9.8/summary.json) · [Prism](checkpoints/ray-v9.8/prism.json)

### Ray v9.7 · Scaling & Distillation

Scaling from 17M to 68M raised paired rule transfer from **10.34% to 22.99%** without distillation. Qwen supervision reached only 17 training rows. Plain 68M led two-step plan selection with Prism at **52.25%**. CE and JEPA predicted identical ranks on this panel.

[Study](docs/RAY_V97.md) · [Weights](checkpoints/ray-v9.7/) · [Results](checkpoints/ray-v9.7/summary.json) · [Prism](checkpoints/ray-v9.7/prism.json)

### Ray v9.6 · Semantic Abstraction

17M, three seeds. On 72 new synthetic pairs, exact paired accuracy rose from 1.85% to 6.02% with v9.4 distillation and 13.43% without it. A constant guess scores 16.67%. Both variants improved on indirect human spatial commands, while exceptions remained unsolved. No default changes.

[Study](docs/RAY_V96.md) · [Weights](checkpoints/ray-v9.6/) · [Results](checkpoints/ray-v9.6/summary.json) · [Candidate data](docs/RAY_CORPORA.md) · [Teacher pilot](docs/DISTILLATION.md)

### Ray v9.5 · Hybrid Semantic Reasoning

One 17M encoder, two decision heads. On 56 fresh synthetic pairs the hybrid scored 12.27% vs 8.33% for the v9.4 parser (+3.94 pp, conditional interval −2.31 to +8.10). Legacy exact dropped 5.06 pp. On selected human SCONE commands it found affected positions in 96.25% of removals and 10.42% of swaps. A lexical control solves this filtered subset. No default changes.

[Study](docs/RAY_V95.md) · [Weights](checkpoints/ray-v9.5/) · [Results](checkpoints/ray-v9.5/summary.json) · [Ray + Prism](checkpoints/ray-v9.5/planning.json) · [Roadmap](docs/ROADMAP.md)

### Ray v9.4 · Semantic Logic

17M, three seeds. On 56 fresh synthetic pairs the parser improved from 2.08% to 6.25% macro paired exact. Removing the extra answer loss yielded 6.94%. Direct prediction reached 13.43% but lost 18.90 pp on legacy exact. On the earlier v9.3 transfer panel, paired exact rose from 49.07% to 83.33%. Playground keeps v9.3.

[Study](docs/RAY_V94.md) · [Weights](checkpoints/ray-v9.4/) · [Results](checkpoints/ray-v9.4/summary.json) · [Roadmap](docs/ROADMAP.md)

### Ray v9.3 · Rule paraphrases

Ettin 17M, three seeds, 48 new synthetic pairs. Both phrasings must yield the correct set of ranks. Macro paired accuracy rose from 21.30% to 49.07% (+27.78 pp). Atomic commands reached 100% paired, while unfamiliar two-place constructions stayed at 0%. The CLI and Inspector defaults are unchanged.

[Study and sizing strategy](docs/RAY_V93.md) · [Weights](checkpoints/ray-v9.3/) · [Results](checkpoints/ray-v9.3/summary.json) · [Playground](#playground)

### Ray v9.2 · Compositional Reasoning

The 17M parser solved all 24 held-out nested instructions in all three runs. With a fixed Prism v0.10 forecast model, one-step action selection improved on synthetic commands over SCONE states. Adding domain-specific wording exposed a major regression.

| Exact decision | v9.1 | v9.2 |
|---|---:|---:|
| Nested rules, all four objects | 48.61% | 100% |
| Prior OR phrases | 75% | 75% |
| Product wording | 32.29% | 7.29% |
| Document wording | 48.96% | 11.46% |
| Game wording | 50.00% | 22.92% |
| Choose one of three actions with Prism | 52.04% | 91.02% |

The experimental demo separates numbers from predicates by default. Use `--full-text` to test the domain prefix. The default CLI and [Inspector](inspector/) remain unchanged.

[Study and demo](docs/RAY_V92.md) · [Weights](checkpoints/ray-v9.2/) · [Results](checkpoints/ray-v9.2/summary.json) · [Planning](checkpoints/ray-v9.2/planning.json)

### Ray v9.1 · Learned Rule Decomposition

A 17M model predicts a seven-slot program from text. A fixed stack interpreter applies it to four ranked objects. On held-out XOR with a negated left argument, all four decisions were correct in **48.61%** of groups, compared with 1.39% for a direct mask trained on the same examples and 0% for v9 Executor. Only 24 distinct instructions were tested. Individual runs ranged from 4.17% to 100%.

Prism v0.10 predicted the next state for 899 Alchemy scenes. With those forecasts, Ray solved 95.18% of explicit OR groups and 46.61% of nested groups. The combined pipeline uses two separate models. Default CLI and [Inspector](inspector/) remain unchanged.

[Study and demo](docs/RAY_V91.md) · [Weights](checkpoints/ray-v9.1/) · [Results](checkpoints/ray-v9.1/summary.json) · [Prism integration](checkpoints/ray-v9.1/cascade.json)

### Ray v9 · Neural Rule Executor

Two matched 16.83M models judge four named scores at once. The Executor encodes the rule separately and binds objects to rank positions using explicit numeric comparisons. Joint reads the full table with each question.

| Three seeds | Joint | Executor |
|---|---:|---:|
| Unseen rank combinations | **54.30%** | 51.04% |
| All four people correct | **7.17%** | 4.17% |
| Same decisions after reversing the table | 74.75% | **100%** |
| Familiar single ranks | 98.82% | **100%** |
| Four-person request p50, Apple M1 | 4.55 ms | **2.82 ms** |

Joint won the primary test. A separate hand-written OR parser reached 97.92% for Joint and 100% for Executor on the 75% of groups it supports. These are exploratory grammar-assisted results. The experimental interface requires four distinct scores. The general CLI and [Inspector](inspector/) are unchanged.

[Study and demo](docs/RAY_V9.md) · [Weights](checkpoints/ray-v9/) · [Results](checkpoints/ray-v9/summary.json)

### Ray v8.4 · Rule Understanding

Ray learned to judge every person under two criteria per scoreboard. The 17M model still scores each question independently. Across three seeds it gained 6.76 percentage points on four unseen combinations of ranks (paired 95% interval +6.17 to +7.35).

| Three-seed mean | v8.3 | v8.4 |
|---|---:|---:|
| Held-out rank combinations | 49.41% | 56.17% |
| All four people correct | 0.17% | 8.50% |
| Both phrasings correct | 40.81% | 39.04% |
| Three other v8.3 operations | 50.89% | 51.78% |
| Six prior skills | 57.15% | 55.02% |

Second place was explicitly trained. Broader transfer remains inconclusive. The default CLI and [Inspector](inspector/) are unchanged. [Study and demo](docs/RAY_V84.md) · [Weights](checkpoints/ray-v8.4/) · [Results](checkpoints/ray-v8.4/summary.json)

### Ray v8.3 · Semantic Transfer

**Transfer to new rules declined.** We continued three v8.2 checkpoints on 1.6 million decisions each. Paired wording, contrastive examples, entailment and evidence ranking helped several familiar tasks. On four newly held-out operations the accuracy change was −4.35 percentage points (paired 95% interval −8.08 to −0.71).

| Three-seed mean | v8.2 with Prism supervision | v8.3 |
|---|---:|---:|
| New operations, primary | 52.06% | 47.71% |
| Both phrasings correct on new operations | 44.75% | 34.08% |
| Six prior skills | 54.48% | 57.15% |
| Natural phrasing v6.5 | 75.18% | 77.99% |
| BoolQ validation | 65.77% | 66.79% |
| SciFact nDCG@10, Ray | 0.558 | 0.571 |
| SciFact nDCG@10, BM25 + Ray | 0.654 | 0.659 |
| BoolQ calibration error ↓ | 2.28% | 9.11% |

BM25 alone scored 0.662. Keep it as the retrieval baseline. The [Inspector](inspector/) and default CLI are unchanged. Try the experimental model with `python -m experiments.ray8_demo --v83 --choices blue red` and local Ettin weights.

[Study and research sources](docs/RAY_V83.md) · [Weights](checkpoints/ray-v8.3/) · [Paired results](checkpoints/ray-v8.3/summary.json)

### Ray v8.2 · Skill Preservation

We continued Ettin 17M from v8.1 on **10 million decisions without MS MARCO**. Both branches use mixed replay, a curriculum, a penalty for drifting from the parent weights and PCGrad. One branch also learns from Prism v0.10 scores. Ray runs alone at test time.

| Three-seed mean | v8.1 | v8.2 control | v8.2 with Prism supervision |
|---|---:|---:|---:|
| Six prior skills, macro | 47.02% | 53.56% | 54.48% |
| Alchemy first action | 13.76% | 45.94% | 46.46% |
| Negation, all four correct | 28.82% | 45.14% | 48.54% |
| Unseen rule families | 52.11% | 51.15% | 51.69% |
| Natural phrasing v6.5 | 80.99% | 75.91% | 75.18% |
| BoolQ validation | 66.73% | 65.89% | 65.77% |
| SciFact nDCG@10 | 0.573 | 0.560 | 0.558 |

Prism supervision added 0.92 percentage points to the six-skill mean. Its effect on Alchemy was inconclusive (+0.52 points, 95% paired interval −0.63 to +1.71). Transfer to new rules remains near chance. The CLI default stays on v6.5. [Study and demo](docs/RAY_V82.md) · [Weights](checkpoints/ray-v8.2/) · [Paired results](checkpoints/ray-v8.2/summary.json)

### Ray v8.1 · Generalization

Trained from the base Ettin 17M on **5,000,000 decisions**, excluding MS MARCO and v8 weights from training. The four task heads are unchanged. The new recipe uses grouped SQuAD ranking, RoBERTa-large-MNLI supervision and a separate calibration split. [Report and demo](docs/RAY_V81.md) · [Weights and results](checkpoints/ray-v8.1/) · [Data audit](checkpoints/ray-v8.1/audit.json)

| Three-seed mean | Ray v8 | Ray v8.1 |
|---|---:|---:|
| BoolQ accuracy | **69.12%** | 66.73% |
| BoolQ calibration error ↓ | 8.76% | **2.77%** |
| SciFact nDCG@10 | 0.462 | **0.573** |
| RTE accuracy | 52.35% | **63.54%** |
| COPA accuracy | **53.67%** | 45.00% |
| Held-out operators | 53.05% | 52.11% |

BM25 alone reached 0.662 on SciFact. The transfer results are mixed, so the default CLI remains v6.5. The [Inspector](http://127.0.0.1:8765/) still covers the earlier releases. For v8.1 use `python -m experiments.ray8_demo --v81 --choices blue red` with local Ettin weights.

### Ray v8 · Universal Decision Model

Four task heads share Ettin 17M. We trained three seeds on the same 3 million decisions (2.63 million distinct tokenized records). Compared with v6.5, average BoolQ accuracy rose from **53.79% to 69.12%**. SciFact nDCG@10 rose from 0.391 to 0.462, still below BM25 at 0.662. RTE, COPA and unfamiliar rules show no clear transfer gain. On first-step Alchemy commands the two models agreed only 151 times out of 899, with 141 correct. Prism alone got 808 correct. The default CLI remains v6.5.

Research only under the [MS MARCO terms](https://microsoft.github.io/msmarco/Notice.html). [Study and demo](docs/RAY_V8.md) · [Weights and results](checkpoints/ray-v8/)

### Prism v0.10 · Learned verification

A 3,746-parameter verifier on frozen Ettin 17M trained on **500,000 candidate checks** across 50,533 contexts. On 899 human Alchemy sequences, perfect five-step runs rose from 416 to **428** with the same search width. On 100 synthetic 20-step game sequences, neither version got every step right. [Study and demo](docs/PRISM_V010.md) · [Weights and results](checkpoints/prism-v0.10/)

### Prism v0.9 · Self-correcting world model

With the same four-hypothesis search, Ettin 17M got all five states right in **416 of 899** human-written Alchemy scenarios, up from 211 with v0.8 weights. Repeating the original examples at the same training budget yielded 395. Revising earlier states improved final accuracy (472 vs 458 correct) but reduced perfect runs (416 vs 427) compared with choosing one legal action at each step. [Study and demo](docs/PRISM_V09.md) · [Weights and results](checkpoints/prism-v0.9/)

### Prism v0.8 · Language grounding

On 4,495 human-written SCONE Alchemy commands, tuning the top two Ettin 17M blocks and final normalization raised exact action accuracy from **50.28% to 68.52%** with the correct current state. On 3,423 compatible commands, v0.7 reached 15.37% and v0.8 reached 66.87% after task-specific training and added history. Using its own predictions, v0.8 got every step right in **127 of 899** five-command scenarios. [Study and demo](docs/PRISM_V08.md) · [Weights and results](checkpoints/prism-v0.8/)

### Prism v0.7 · Neural object binding

With 2–16 objects, both transition heads tracked all 100 steps when given correct actions. For four held-out English instructions, exact final accuracy fell to 17.38% with Ettin and 0% with a linear reader. Restricting pointers to known inventory names raised this to 44.53% and 18.16% in an exploratory rerun. [Study and demo](docs/PRISM_V07.md) · [Data roadmap](docs/PRISM_DATA.md) · [Weights](checkpoints/prism-v0.7/)

### Prism v0.6 · Abstract world modeling

Both CE and JEPA predicted every step correctly on 3,072 held-out inventory trajectories with new names. On four-step cases, v0.5 reached 0.59% and 0% final accuracy respectively in the matched CPU rerun. A parser now binds exact names to fields and a shared neural update predicts counts. This result covers four objects, values 0–7 and eight fixed command templates. [Controls and demo](docs/PRISM_V06.md) · [Weights and results](checkpoints/prism-v0.6/)

### Prism v0.5 · World modeling

After four actions with familiar names, step-by-step classification predicted all four final counts correctly in **61.72%** of cases. JEPA reached **6.84%**. With new names, accuracy fell to 0.39% and 0.00%. Paired interventions test whether changing the first action affects the last destination. [Results and demo](docs/PRISM_V05.md) · [Data](data/prism-v05/) · [Weights](checkpoints/prism-v0.5/)

### Prism v0.4 · Replay and distillation

Both methods trained on the same 2,097,152 transitions with mixed replay and a frozen Ray teacher. With 512 labels per task, direct classification reached **68.74%** transfer accuracy and JEPA reached **66.78%**. Both retained familiar order skills. JEPA led on previously learned logical rules (81.95% vs 77.66%). [Study](docs/PRISM_V04.md) · [Weights and results](checkpoints/prism-v0.4/)

### Prism v0.3 · Predictive pretraining

After 2,097,152 synthetic transitions, Prism scored 65.53% versus Ray’s 63.73% on three transfer tasks with 512 labels per task. The gain came from one new operation. With 32 labels Ray led by 0.65 points. Before adaptation, prior order accuracy fell from 78.29% to 50.80%, so Prism remains experimental. [Study](docs/PRISM_V03.md) · [Data](data/prism-v03/) · [Weights](checkpoints/prism-v0.3/)

## Nano v7 · Learning from demonstrations

The experimental 17M model learns a temporary Yes/No rule from labeled
integer triples. Its frozen v6.6 encoder and 51,872-parameter rule head
use both text embeddings and explicit numeric features. The published CLI
still defaults to v6.5. Run v7 from this checkout after [setup](#quickstart).

```sh
python -m brizolite.cli --model 7 --demo 8,2,4=Yes --demo 1,7,5=No --demo 6,3,2=Yes --demo 2,8,1=No 7,1,3
```

Use 2–12 distinct examples with both labels and a fresh query. Each
record contains three integers from 1 to 12. The optional JSON margin
is an uncalibrated decision score. Ordinary text predictions are unchanged.

| Accuracy | v6.6 text, 8 examples | Numeric ridge, 8 | Untrained head, 8 | v7, 2 | v7, 4 | v7, 8 |
|---|---:|---:|---:|---:|---:|---:|
| Held-out operations | 50.00% | 69.06% | 67.71% | 61.88% | 68.33% | 72.50% |
| Familiar operations | 50.03% | 73.54% | 72.43% | 68.40% | 77.50% | 84.44% |

Shuffling demonstration labels reduced held-out accuracy to 50.94%.
The gain over numeric ridge was inconclusive (95% interval −1.04 to
+7.81 pp). Parity remained near chance. This numeric benchmark differs
from the v6.6 verbal task suite. [Protocol and rule-switch tests](docs/NANO_V7.md).

## CLI

Install with [uv](https://docs.astral.sh/uv/) without cloning the repository.

```sh
uv tool install --python 3.12 https://raw.githubusercontent.com/ihky1/brizolite/main/releases/brizolite-6.5.0-py3-none-any.whl
brizolite
```

Type English text, a question and optional answers separated by `|`.
Press Enter for Yes/No. A blank text ends the session. For repeated queries,
the interactive session keeps the model loaded.

```sh
brizolite "The gate is locked. The door is unlocked." "Is the gate locked?"
brizolite "The lamp is on." "What is the lamp status?" On Off
brizolite --json --model 6.3 "The soup is hot." "Is the soup cold?"
```

The default is Nano v6.5 Semantic Joint 17M, seed 17. Yes/No scores use the checkpoint’s calibrated temperature. On first use, the CLI downloads
the pinned Ettin base from Hugging Face and the tuned parameters from GitHub,
checks SHA-256 and caches them under `~/.cache/brizolite`. Set `BRIZOLITE_HOME`
to change this directory. Input stays on your machine. Use `brizolite --download`
to prepare the cache and `brizolite --offline` to require local inference assets.
The model scores 2–8 answers. Use `--type score` for ordinal options. Each
text + question + candidate must fit within 128 tokens. Scores can be confidently
wrong. [Review the v6.5 tests and limitations](docs/NANO_V65.md).

## Nano Inspector

From the repository root, after installing the dependencies below, run
`python -m inspector` and open [localhost:8765](http://127.0.0.1:8765).
The interface defaults to English. Select UA for Ukrainian. Add answers with Enter or + and remove them with ×. Use English examples for these checkpoints.
The app uses local `.ettin` weights if present, otherwise the pinned Hugging Face model.

Compare two checkpoints on the same closed set of 2–8 answers. The last
number in each selector is the training seed. v5 NLL is the matched control.
Switch A/B to inspect the actual token IDs, 256- or 512-dimensional vectors, attention
rows, logits and probabilities. For Reader, Cross A/B are its two learned
queries per candidate. Attention alone cannot establish why a decision changed.
Click a word to rerun both predictions without it.

The time shown covers one CPU `predict()` call, including tokenization.
It excludes model loading and the separate diagnostic forward pass.
Treat it as a single observation. Joint has a 128-token limit per combined
candidate, Reader and Pooled apply the limit separately to each input block.

## Quickstart

Run from the repository root with Python 3.12 and [uv](https://docs.astral.sh/uv/).

```sh
uv venv --python 3.12
uv pip install -r requirements.txt
source .venv/bin/activate
```

The first run downloads a pinned revision of [Ettin 17M](https://huggingface.co/jhu-clsp/ettin-encoder-17m/tree/987607455c61e7a5bbc85f7758e0512ea6d0ae4c). Pass `path=".ettin"` to use a local copy.

```python
from brizolite.v3 import NanoV3

model = NanoV3("reader").restore("checkpoints/nano-v3/reader-17.safetensors")
state = "Please do not refund me. Send me a replacement."

def ask(text):
    return dict(type="noul", instructions=text,
                criteria={"true": "Yes", "false": "No"}, open_set=False)

answers = model.predict(state, {
    "refund": ask("Does the author ask for a refund?"),
    "replace": ask("Does the author ask for a replacement?"),
})
for key, probabilities in answers.items():
    print(key, round(probabilities["true"], 3))
```

The example above is a **failure case**. Reader v3 (seed 17) assigns both requests a probability near 1.0, missing the negation. [Compare both phrasings across all checkpoints](checkpoints/nano-v3/example.json).

Each answer is a distribution over caller-defined IDs. For an open choice, `__null__` represents the possibility that no listed option fits. The model accepts English text and short inputs. **Research preview** — probabilities can be overconfident on unseen tasks.

## How Nano compares with other System 1 approaches

Here **System 1** means making a bounded decision without generating a chain of
text. We use this as a functional comparison. The systems below have different
training objectives and interfaces.

### Reference systems

[Benchmark and README convention](docs/BENCHMARKS.md) · [Versioning](docs/VERSIONING.md)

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

### Practical checks · Ray v6.5 CLI

With short input windows, the default CLI reached 47.31% on BoolQ validation (always Yes 62.17%). Sorting BM25’s top ten SciFact results by Ray’s relevance answer reduced nDCG@10 from 0.662 to 0.388. The original 0.370 used document IDs by mistake. These zero-shot probes use a single prompt each. [Protocol](docs/PRISM_V010.md) · [Corrected measurements](checkpoints/ray-v8/v65.json)

### Universal transfer · v6.6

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

[Protocol, retention and per-rule results](docs/NANO_V66.md) · [Native inference experiment](docs/NATIVE.md)

### Measured on the same 320 held-out texts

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

[Protocol and breakdown](docs/NANO_V61.md) · [NLI evaluation](experiments/nli61.py) · [Pinned revisions and scores](checkpoints/nano-v61/nli.json)

### Response time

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

[Benchmark code](experiments/latency62.py) · [Measurements](checkpoints/nano-v6.2/latency.json)

### Scaling Joint from 17M to 68M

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
two irrelevant facts. [Protocol, paired intervals and memory measurements](docs/NANO_V63.md)

## Versioning

A **major** version changes the capability under investigation or how Nano
processes a request. A **minor** version tests a variation within that research
question. A **patch** corrects a reproducibility issue. Extending logical
composition to more operators is v6.1. Learning a task from demonstrations
at inference would be v7. [Decision rules and examples](docs/VERSIONING.md)

## Experiments

**Nano v6.5** improved accuracy on held-out English phrasing and topics
from 57.45% to 59.58%. Answers changed across paraphrases more often
(24.06% → 27.08%). New task accuracy fell from 54.65% to 51.08%.
Temperature scaling reduced the new model’s calibration error on the
phrasing test from 33.61% to 18.92%. [Audit and controls](docs/NANO_V65.md).

**Nano v6.4** improved accuracy on held-out objects from 54.97% to 58.88%.
A matched control reached 59.04%. New task types fell from 56.04% to 54.65%
and negation quartets from 26.32% to 21.81%. [See the paired tests](docs/NANO_V64.md).

**Nano v6.2** brought Joint back to 97.50% on held-out light pairs.
Full tables rose from 43.12% to 59.53% on familiar topics and from
10.05% to 10.89% on unfamiliar ones. [See the controls and per-rule results](docs/NANO_V62.md).

**Nano v6.1** improved Joint accuracy on held-out vocabularies from 55.08% to
61.05%. Accuracy on v6’s held-out light pairs fell from 96.25% to 80.12%.
[Read the full report](docs/NANO_V61.md).

![Nano v5 compared with v4.1 and a matched NLL-only control](docs/nano-v5.svg)

**Nano v5** trains on pairs where one fact changes. On the original negation test, Joint answered all four questions correctly in 34.2% of cases, up from 13.5% for v4.1. Ordinary fine-tuning on the same examples reached 32.7% and performed better on unseen topics. [Read the controlled comparison](docs/NANO_V5.md).

| Version | Research question | Resources |
|---|---|---|
| **Ray Nova-15.2** | Can a learned mixture preserve semantic transfer? | [Study](docs/RAY_V152.md) · [Scores](checkpoints/ray-v15.2/summary.json) |
| **Ray Nova-15.1** | Do rewritten claims transfer across domains? | [Study](docs/RAY_V151.md) · [Scores](checkpoints/ray-v15.1/summary.json) |
| **Ray Nova-15** | Can independent statement checks improve transfer? | [Study](docs/RAY_V15.md) · [Scores](checkpoints/ray-v15/summary.json) |
| **Ray Nova-14.5** | Does permutation training reduce answer bias? | [Study](docs/RAY_V145.md) · [Scores](checkpoints/ray-v14.5/summary.json) |
| **Ray Nova-14.4** | How much progress comes from the decision interface? | [Study](docs/RAY_V144.md) · [Scores](checkpoints/ray-v14.4/summary.json) |
| **Ray Nova-14.3** | Does direct distillation preserve prior skills? | [Study](docs/RAY_V143.md) · [Scores](checkpoints/ray-v14.3/summary.json) |
| **Ray Nova-14.2** | Does teacher supervision improve cross-task decisions? | [Study](docs/RAY_V142.md) · [Scores](checkpoints/ray-v14.2/summary.json) |
| **Ray Nova-14.1** | Do criterion changes and full option lists improve transfer? | [Study](docs/RAY_V141.md) · [Scores](checkpoints/ray-v14.1/summary.json) |
| **Ray Nova-14** | Does relative scoring transfer to unseen decision families? | [Study](docs/RAY_V14.md) · [Scores](checkpoints/ray-v14/summary.json) |
| **Ray Nova-13** | Does separate encoding of facts and criteria improve transfer? | [Study](docs/RAY_V13.md) · [Scores](checkpoints/ray-v13/summary.json) |
| **Ray Nova-12.7** | Can Ray preserve answers while recognizing opposite meanings? | [Study](docs/RAY_V127.md) · [Scores](checkpoints/ray-v12.7/summary.json) |
| **Ray Nova-12.6** | Can Ray select skills from text alone? | [Study](docs/RAY_V126.md) · [Scores](checkpoints/ray-v12.6/summary.json) |
| **Ray Nova-12.5** | Can isolated adapters preserve skills alongside session memory? | [Study](docs/RAY_V125.md) · [Scores](checkpoints/ray-v12.5/summary.json) |
| **Ray Nova-12.4** | Can Ray track five updates on new rules? | [Study](docs/RAY_V124.md) · [Scores](checkpoints/ray-v12.4/summary.json) |
| **Ray Nova-12.3** | Can Prism forecast four interventions in one pass? | [Study](docs/RAY_V123.md) · [Scores](checkpoints/ray-v12.3/summary.json) |
| **Ray Nova-12.2** | Do latent edits improve generalization? | [Study](docs/RAY_V122.md) · [Scores](checkpoints/ray-v12.2/summary.json) |
| **Ray Nova-12.1** | Does adapting every layer help decisions track changing facts? | [Study](docs/RAY_V121.md) · [Scores](checkpoints/ray-v12.1/summary.json) |
| **Ray Nova-12** | Can a 0.6B causal model transfer decisions in a single pass? | [Study](docs/RAY_V12.md) · [Scores](checkpoints/ray-v12/summary.json) |
| **Ray Core-11.1** | Does explicit relational supervision improve decisions? | [Study](docs/RAY_V111.md) · [Ablations](checkpoints/ray-v11.1/panels.json) |
| **Ray Core-11** | Does iterative refinement help transfer across wording and domains? | [Study](docs/RAY_V11.md) · [Scores](checkpoints/ray-v11/analysis.json) |
| **Prism v0.10** | Can a learned verifier prevent harmful revisions? | [Report](docs/PRISM_V010.md) · [Results](checkpoints/prism-v0.10/) |
| **Prism v0.9** | Can predicted histories, clarification and state revision improve five-step execution? | [Report](docs/PRISM_V09.md) · [Results](checkpoints/prism-v0.9/) |
| **Prism v0.8** | Can Ettin ground human instructions in objects and prior actions? | [Report](docs/PRISM_V08.md) · [Results](checkpoints/prism-v0.8/) |
| **Prism v0.7** | Can learned word pointers bind new names over long trajectories? | [Report](docs/PRISM_V07.md) · [Results](checkpoints/prism-v0.7/) |
| **JEPA v0.2** | Can a text command predict order changes? New wording reached 43.75% and 57.58% exact accuracy on transitions requiring a change. | [Report](docs/JEPA_V02.md) · [Data](data/jepa-v02/) · [Weights](checkpoints/jepa-v0.2/) |
| **JEPA v0.1** | Can a predictor update a lamp state? | [Pilot](docs/JEPA_PILOT.md) |
| **Ray v9.2** | Do deeper balanced programs improve stability and action selection? | [Report](docs/RAY_V92.md) · [Results](checkpoints/ray-v9.2/) |
| **Ray v9.1** | Does program supervision improve nested rule transfer? | [Report](docs/RAY_V91.md) · [Results](checkpoints/ray-v9.1/) |
| **Ray v9** | Does explicit object binding help transfer to unseen rank combinations? | [Report](docs/RAY_V9.md) · [Results](checkpoints/ray-v9/) |
| **Ray v8.4** | Can Ray combine ranking rules it learned separately? | [Report](docs/RAY_V84.md) · [Results](checkpoints/ray-v8.4/) |
| **Ray v8.3** | Do paired prompts improve transfer to unseen operations? | [Report](docs/RAY_V83.md) · [Results](checkpoints/ray-v8.3/) |
| **Ray v8.2** | Does Prism supervision preserve earlier skills during continued training? | [Report](docs/RAY_V82.md) · [Results](checkpoints/ray-v8.2/) |
| **Ray v8.1** | Do stronger supervision and hard negatives improve transfer? | [Report](docs/RAY_V81.md) · [Results](checkpoints/ray-v8.1/) |
| **Ray v8** | How far do four decision heads transfer across QA, ranking and actions? | [Report](docs/RAY_V8.md) · [Results](checkpoints/ray-v8/) |
| **Nano v7** | Can labeled examples specify a temporary rule? | [Report](docs/NANO_V7.md) · [Rule heads](checkpoints/nano-v7/) · [Usage](#nano-v7--learning-from-demonstrations) |
| **Nano v6.6** | Can a model apply unseen rules? | [Report](docs/NANO_V66.md) · [Weights](checkpoints/nano-v6.6/) · [Inspector](http://127.0.0.1:8765/#v66) |
| **Nano v6.5** | How do paraphrasing and replay affect transfer and confidence? | [Report](docs/NANO_V65.md) · [Weights](checkpoints/nano-v6.5/) · [Inspector](http://127.0.0.1:8765/#v65) |
| **Nano v6.4** | Can Joint track the right object when other facts change? | [Report](docs/NANO_V64.md) · [Weights](checkpoints/nano-v6.4/) · [Inspector](http://127.0.0.1:8765/#v64) |
| **Nano v6.3** | Does a larger Joint encoder generalize better? | [Report](docs/NANO_V63.md) · [Weights](checkpoints/nano-v6.3/) · [Inspector](http://127.0.0.1:8765/#v63) |
| **Nano v6.2** | Do balanced truth tables and mixed replay improve transfer? | [Report](docs/NANO_V62.md) · [Weights](checkpoints/nano-v6.2/) · [Inspector](http://127.0.0.1:8765/#v62) |
| **Nano v6.1** | Do new operators transfer across domains? | [Report](docs/NANO_V61.md) · [Weights](checkpoints/nano-v61/) · [Inspector](http://127.0.0.1:8765/#v61) |
| **Nano v6** | Can the same model combine known facts in unseen pairs? | [Report](docs/NANO_V6.md) · [Weights](checkpoints/nano-v6/) · [Inspector](http://127.0.0.1:8765/#v6) |
| **Nano v5.1** | Which negation penalties help transfer? | [Report](docs/NANO_V51.md) · [Weights](checkpoints/nano-v51/) · [Kaggle pilot](docs/nano-v51-kaggle.ipynb) |
| **Nano v5** | Can a model respond to negation without changing unrelated answers? | [Report](docs/NANO_V5.md) · [Weights](checkpoints/nano-v5/) |
| Nano v4.1 | Do six epochs improve generalization? | [Report](docs/NANO_V41.md) · [Weights](checkpoints/nano-v41/) |
| Nano v4 | What changes with 50,000 mixed examples at the same update budget? | [Report](docs/NANO_V4.md) · [Weights](checkpoints/nano-v4/) |
| Nano v3 | Does tuning the last two Ettin blocks help with unfamiliar wording? | [Report](docs/NANO_V3.md) · [Weights](checkpoints/nano-v3/) |
| Nano v2 | When should the question interact with the text? | [Three architectures](docs/NANO_V2.md) · [Weights](checkpoints/nano-v2/) |
| Nano v1 | Can a frozen encoder support a two-query reader? | [Pilot](docs/PILOT.md) · [Weights](checkpoints/nano-v1/) |

**Reader** turns each option into two queries over shared text tokens. **Joint** encodes the text and each option together, repeating the text for every candidate. **Pooled** compares independently averaged vectors. All three use the same pretrained encoder.

### Reproduce Nano v5

[Build the v4 corpus](data/nano-v4/SOURCES.md), then run the [contrastive experiment](docs/NANO_V5.md#відтворення). Load a Joint checkpoint with `NanoV3("joint").restore("checkpoints/nano-v5/contrast/joint-17.safetensors")`. The control weights use the same path under `nll/`.

### Reproduce Nano v4.1

[Build the dataset](data/nano-v4/SOURCES.md), then follow the [six-epoch protocol](docs/NANO_V41.md#відтворення). For inference, use the quickstart class with `checkpoints/nano-v41/reader-17.safetensors`.

### Reproduce Nano v4

[Build the dataset](data/nano-v4/SOURCES.md), then run the [v4 experiment](docs/NANO_V4.md#відтворення). To use v4 with the quickstart above, keep the same model class and load `checkpoints/nano-v4/reader-17.safetensors`.

### Reproduce Nano v3

```sh
python -m unittest
python -m experiments.v3
python -m experiments.v3 --test
```

Training writes to `runs/v3/` and leaves the published checkpoints untouched. The [paired dataset generator](brizolite/criteria.py) and [original corpus](data/nano/) provide 9,960 synthetic training examples. The [benchmark guide](docs/NANO.md) covers the original JSONL format and metrics.

### Research notes

[Design proposal](docs/V02.md) · [Architecture](docs/ARCHITECTURE.md) · [Training plan](docs/TRAINING.md) · [Paper notes](docs/PAPERS.md) · [Original idea](docs/IDEA.md)

---

<img src="brand/ray/mark.svg" width="26" alt="Ray"> **brizolite** takes its name from an imaginary stone that hums in moonlight and becomes weightless for ten seconds when someone whistles nearby.

[Apache License 2.0](LICENSE) © 2026 Hlib Kyba
