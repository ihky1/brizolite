# brizolite — the idea and the evidence

> Start with the [v0.2 research proposal](V02.md) for the first experiment,
> revised coverage and isolation guarantees, and evaluation targets.

Consolidated statement of what brizolite is, how the architecture works, and
what the papers say. Companion documents: [ARCHITECTURE.md](ARCHITECTURE.md)
(design details and tables), [PAPERS.md](PAPERS.md) (full reading ledger),
[TRAINING.md](TRAINING.md) (compute plan). Written 19 Dec 2026; all paper
numbers are the authors' own and none has been replicated here.

> brizolite is a feather-light, semi-translucent stone that slowly hums when
> exposed to moonlight and turns completely weightless for ten seconds
> whenever someone whistles nearby.

The brand is always lowercase: `brizolite`, even at the start of a sentence.

---

# Part I — The idea

## 1. What brizolite is

brizolite is a **decision-native System 1 model**: given a state (a message,
record, document, JSON, eventually an image) and a set of typed questions with
explicit options, it returns a **calibrated probability distribution over the
options of each question, in one forward pass, without generating text**.

- A *System One model* (TypeSafe named the class with Jev on 15 Sep 2026) makes
  fast, structured judgments that code consumes directly. Like Kahneman's
  System 1: fast, intuitive, immediate.
- brizolite is not a chatbot, not a reasoning model, not an extraction
  generator. Its output space is a simplex over caller-declared options.
  Therefore it cannot hallucinate a format, emit a type error, or go off the
  rails in free text. Decisions and policy live in surrounding code.
- The stone metaphor is the design brief: **feather-light** (small enough to
  run on CPU, in a browser, on an MCU), **semi-translucent** (you can see
  through it: probabilities, coverage, abstention), **hums in moonlight**
  (responds to state and question), **weightless for ten seconds** (one
  instant pass and out of the way).

### The contract

Request:

```json
{
  "state": "Customer was charged twice for invoice #4411 and threatens to cancel.",
  "questions": {
    "queue": {"type": "choice", "instructions": "Which team should handle this?",
              "criteria": {"billing": "Invoices, payments, refunds",
                           "technical": "Bugs and outages",
                           "other": "Anything else"}},
    "urgent": {"type": "noul", "instructions": "Does this need urgent human attention?",
               "criteria": {"true": "Needs attention today", "false": "Can wait"}},
    "severity": {"type": "score", "instructions": "How severe is this issue?",
                 "criteria": ["low", "medium", "high"]}
  }
}
```

Response (all typed values are computed from the distributions in code):

```json
{
  "answers": {
    "queue":    {"type": "choice", "choice": "billing",
                 "probabilities": {"billing": 0.91, "technical": 0.06, "other": 0.03},
                 "coverage": 0.98, "abstain": false, "prediction_set": ["billing"]},
    "urgent":   {"type": "noul", "noul": 0.42, "abstain": false},
    "severity": {"type": "score", "score": 1.4,
                 "probabilities": {"low": 0.08, "medium": 0.44, "high": 0.48},
                 "abstain": false}
  }
}
```

Primitives: `noul` (probability a statement is true), `choice` (one of K
described options), `score` (ordered rubric levels; expected numeric value).
Every primitive is represented internally as a **distribution over explicit
options** — `noul` is a two-option question (`false`, `true`), `choice` is its
option list, `score` is ordered levels with numeric values. That unifies
scoring, coverage and calibration.

### Requirements (R1–R8)

- **R1 Single pass.** One forward pass answers every question. No output tokens,
  no autoregressive decoding, no parsing.
- **R2 Question isolation.** A question's answer does not depend on which other
  questions accompany it. Dependencies are explicit in code (compose a later
  state, or apply a rubric).
- **R3 Order invariance by construction.** Permuting options cannot change an
  answer or a probability.
- **R4 Option-set semantics.** The default set head lets options of one question
  compare after isolated encoding (permutation-equivariant, not IIA).
  `strict_luce` mode removes that comparison, giving scores that depend only on
  state, question and one option, hence Luce's choice axiom. A real trade-off,
  chosen per workload and reported per checkpoint.
- **R5 Null is first class.** "No option fits" is estimated by a coverage head
  that does not depend on how many sibling options exist.
- **R6 Exact numbers where numbers decide.** Deterministic typed value features
  and rule-engine facts for arithmetic, dates, money and counts.
- **R7 Cacheable.** State K/V can be reused across slices and follow-ups; an
  optional bank mode makes recurring option encodings reusable across requests.
- **R8 Authority separation where evidence is untrusted.** Optional trust mode
  bounds how far untrusted text can move a policy-driven decision.

**Non-goals for v0.1:** chat/free text; multi-step reasoning; generating the
option list (separate candidate formalizer); choosing among several
simultaneously correct options via thresholds; image/audio input; being the
sole deciding component of a security guardrail (a decision model can triage
and route; code must hold the authority — see §Part II: OptionChannel).

## 2. The problem and the thesis

General LLM judges are slow (hundreds of ms to seconds), expensive per call,
generate text that must be parsed and can be malformed, and report verbalized
confidence that is overconfident and inconsistent. A software branch needs,
instead, a bounded answer and a trustworthy probability for each option, fast
enough to sit inside code.

Jev (TypeSafe, closed, 15 Sep 2026) proved the category: state + typed
questions -> probabilities, trained with RLCD (details unpublished), 70–500 ms
at $0.042/1M input tokens, output free. Within weeks 379 open implementations
and 248 graded studies appeared (Rafe & Das survey, 29 Oct 2026).

**brizolite's thesis:** the useful System One model is not a wrapper prompt over
a chat LLM, but a **small, decision-native encoder** where the desirable
properties are built in by construction and by proper training:

1. the request is a **prefix tree of blocks** under a block attention mask with
   logical positions, so question isolation, option isolation, option-order
   invariance, and slicing invariance hold as theorems, not as prompt tricks;
2. an optional **set head** gives equivariant comparison inside a question when
   that helps, and `strict_luce` removes it when option-set independence is
   required;
3. a deterministic **numeric front-end** supplies typed value features and
   exact rule-engine facts when the answer depends on arithmetic/dates/counts;
4. **coverage** is a separate head, calibrated per schema, giving a principled
   "none of these" / abstain signal that does not depend on sibling count;
5. **calibration** is fitted per (primitive × option-count bucket), audited
   per schema, per locale, and under shift, with conformal sets and
   Learn-Then-Test thresholds;
6. a **size ladder** from ~10–20M (`brizolite-Nano`) through 100–400M
   (`brizolite-E`, the core) to 0.4–4B (`brizolite-L`, optional distilled
   decoder/encoder) lets the same recipe meet different latency and budget
   envelopes.

**White space.** No single released open model currently combines
by-construction isolation and order invariance, rule-engine numeric facts,
per-bucket/per-schema calibration, a coverage head, cacheable option memory,
and an open feedback loop. Each exists in separate papers or closed systems.
brizolite is the integration, with ablations that show what each part buys.

## 3. Core architecture (brizolite-E)

```
state + typed questions
   │  serialize as a prefix tree of token blocks:
   │  [STATE] root; [Q:choice|noul|score] instruction/criteria;
   │  [OPT]/[LVL] definition text per option (label stays metadata)
   ▼
blocks packed; physical order: questions+options first, state last
   │  block attention mask: token sees own block + ancestors only
   │  logical positions: state 0..S-1; questions start at S; siblings share
   ▼
bidirectional encoder (ModernBERT-family; token embeddings frozen)
   │  optional inputs: typed numeric features + exact fact vectors
   ▼
one vector per block marker (h_S, h_Q_i, h_O_ij)
   │  q_i = LN(W_q [h_S ; h_Q_i] + e_type)
   │  o_ij = LN(W_o h_O_ij)
   ▼
set head (default on; no positions; zero-init out; only place options meet)
   │  o'_ij ; scorer s_ij = MLP([q_i ; o'_ij ; q_i ⊙ o'_ij]) (+ numeric term)
   ▼
softmax(s_i / T_(type, K-bucket)) -> q_i
   ├── Choice: argmax + full distribution
   ├── Score: probabilities + expected level Σ p_k v_k
   ├── Noul: p(true) from the positive option
   └── coverage rho_i = σ((max_k s_ik − b_cov)/τ_cov)
         closed set: p = q ; open set: p_null = 1 − rho, p_k = rho · q_k
```

### 3.1 Backbone

- Bidirectional ModernBERT-family encoder (RoPE, alternating global/local
  attention): ModernBERT-base for smoke tests, ModernBERT-large for the main
  English model, mmBERT-base for multilingual. Encoder, not decoder, because
  the contract never generates text, bidirectional reading inside a block is
  what the task needs, and an encoder is several times cheaper to train and
  run than a comparable decoder. [NDM][Laya/Vega][Beveridge]
- **Freeze the token embedding table.** Train the transformer body, marker
  offsets and new heads. NDM trains 110M body parameters, adds 6.4M new
  parameters against a frozen 197M embedding table. [NDM]
- Reference speeds: ModernBERT-large decision model 4.9 ms on H200 / 60 ms on
  a 14-core Apple M4 Pro CPU [Beveridge]; Laya ~33 ms on a T4 [Laya/Vega].
- A decoder track exists as an optional rung, not as the core (§5.6).

### 3.2 Serialization: a prefix tree of blocks

```
[STATE] state text
  [Q:choice] instruction + criteria descriptions
     [OPT] description text          (one block per option, siblings)
     [OPT] description text
  [Q:noul] instruction + true/false criteria
     [OPT] criterion for true
     [OPT] criterion for false
  [Q:score] instruction
     [LVL] low description           (ordered levels, siblings)
     [LVL] medium description
```

- **Markers** are reserved vocabulary entries (`<state>`, `<q:choice>`,
  `<q:score>`, `<q:noul>`, `<opt>`, `<level>`) with trainable embedding offsets
  initialized to the mean embedding of an equivalent phrase ("Option:",
  "Level:"). The embedding table itself stays frozen. [NDM]
- **Option labels are metadata, not prompt text.** The block carries the
  definition; index-to-label mapping stays in code. Changing only the rendering
  from `{label}: {definition}` to the definition alone made three open
  checkpoints exactly invariant to label renaming; the reverse created label
  override; `yes/no` names produced up to 70.4 pp more decision flips than
  `0/1` names under name-definition reassignment. Decide with the two-call test
  (semantic vs neutral labels), not by assumption. [LabelsOverride][NamePolarity]
- **User text cannot forge markers.** Escape/strip marker spellings in all
  supplied text before tokenization. [Laya/Vega][TrustJev]
- **Physical layout puts questions and options before the state** because the
  encoder is bidirectional and only logical positions + mask carry meaning;
  questions are then never the part truncated when the state is long.
  [Beveridge]
- **Logical positions follow the tree, not the sequence.** State owns `0..S-1`;
  every question starts at `S`; options start at the question's end position.
  Siblings share positions; local attention windows are measured on logical
  positions. [NDM]
- **Overflow.** Large option sets are sliced across sequences, each slice
  repeating state and question; per-option outputs are independent so slices
  merge to the same answers as the full tree [NDM Prop. 3]. A state longer than
  the remaining budget is cut at the limit and the response reports
  `truncated: true`; chunked evidence attention/retrieval is future work.

### 3.3 Mask and logical positions

For token `t` in block `b(t)` and any token `u`:

```
M[t, u] = 0      if block(u) ∈ { block(t) } ∪ ancestors(block(t))
          −inf   otherwise
```

Applied at every layer; local windows use logical positions. Consequences in
exact arithmetic:

1. **Option permutation invariance.** Permuting a question's options permutes
   their outputs and leaves everything else unchanged. No order-consistency
   loss or order augmentation is needed. [NDM][Prism-1]
2. **Question isolation.** A question's output is identical whether or not other
   questions are present. [NDM]
3. **Slicing invariance.** Splitting options over several sequences, or
   evaluating root-to-leaf paths separately, reproduces the full-tree outputs.
   [NDM]
4. The state block attends only to itself; every option sees itself, its
   question and the state; a question sees itself and the state.

`strict_luce` mode is the same tree with the set head disabled and the scorer
depending only on `(question vector, option vector)`. [Prism-1]

### 3.4 Numeric front-end (`facts` module)

Deterministic code for questions whose answer depends on arithmetic, dates,
money, counts or thresholds. [Beveridge]

- **Typed value features.** A parser finds money amounts, dates, times and
  plain numbers. Each occurrence yields 22 features (one-hot kind, signed log
  magnitude, date ordinal, 16 Fourier features of log magnitude), projected by
  a zero-initialized linear layer and added to the token's embedding — the
  model sees `$9,412.50` both as text and as 9412.5.
- **Exact facts.** The same parser feeds a rule engine computing facts per
  question: comparisons (`cmp`, `pair`), `sum`, `count`, `window`, `run`. Each
  fact has 8 numeric features, a kind, an exact yes/no bit and a count. No
  learned parameters.
- **Fact vectors** combine fact features with encoder states of the spans the
  fact refers to.
- **Recursive core.** One transformer layer (width 256, 8 heads) over
  `[question vectors; fact vectors]`, applied three times with shared weights;
  a gated update and a halting head produce a per-step distribution; the final
  distribution is the halting-weighted mixture. A direct path lets each
  question attend to its own facts.
- **Exact yes/no path.** `P(yes) = a0·σ(b) + Σ_j a_j·σ(b + w(2β_j − 1))`, with
  `β_j` the exact bit and `a` a learned selector over "no fact" and the
  question's facts.
- **Numeric operator term** in the option scorer for counting questions
  (gated term from lexical option features and match between an option's
  number and a computed fact).
- Loss additions: CE at each of the three steps weighted by halting
  probabilities + `0.01·KL(halting ‖ geometric prior)` + `0.5·selector loss`.

Start with `facts` off for the language-only baseline and on for
numeric/tabular workloads. It costs ~3.5M parameters on top of the encoder.

### 3.5 Vectors, heads, outputs

From the final hidden states read one vector per block marker:
`h_S`, `h_Q_i`, `h_O_ij`. [NDM] (Laya uses learned `[MASK]` probes before each
option; equivalent role.)

```
q_i  = LN( W_q [h_S ; h_Q_i] + e_type(type_i) )
o_ij = LN( W_o h_O_ij )
```

- **No question-index embedding.** Removing another question must not change
  `q_i`; slot embeddings would leak the request layout. Bound question count by
  token budget, not learned slots. (A deliberate deviation from NDM's 16 index
  slots.)
- **Set head** (default on for Choice and Score; off for Noul and
  `strict_luce`): two pre-LN transformer encoder layers (width 384, 6 heads, no
  positional encoding), attention restricted to one question's option vectors
  plus its question vector; output projections zero-initialized so it starts as
  identity; permutation-equivariant. It is the only place options of one
  question interact. [NDM]
- **Option scorer:** `s_ij = MLP([q_i ; o'_ij ; q_i ⊙ o'_ij])`, shared across
  options (`o'_ij` is the set-head output or `o_ij`), plus the numeric operator
  term when `facts` is on. [NDM][Beveridge]
- **Distribution:** `softmax(s_i / T_type)` over a question's options; `T_type`
  fitted post hoc (per primitive × option-count bucket). For Score, levels are
  an ordered scale: `score = Σ_k p_ik · value_k`, with the RPS loss in training.
- **Noul:** `p(true)` is the probability of the positive option.
- **Coverage head** (one per question): learned `b_cov`, `τ_cov > 0`;

  ```
  ρ_i = σ( (max_k s_ik − b_cov) / τ_cov )
  ```

  `ρ_i` is the probability at least one supplied option is acceptable. It does
  not divide by K: adding options below the current maximum leaves `ρ_i`
  unchanged, unlike a softmax with a "none" option. [Jeva, Prop. 2]
  - Closed-set requests: `p_i = q_i` (ρ reported for diagnostics).
  - Open-set requests: `p_null = 1 − ρ_i`, `p_ik = ρ_i · q_ik`.
  - Coverage loss (`g_i = logit(ρ_i)`, `c_y = Σ_k y_k`):
    `BCEWithLogits(g_i, c_y) − Σ_k y_k log q_ik`. All-null examples train only
    the coverage term, no spurious candidate ranking. [Jeva Eq. 9]

Optional later: a per-option **adequacy** logit computed before the set head
(independent of siblings) for abstention that does not depend on which rivals
were offered. [NDM]

### 3.6 Starter configuration

| Item | Starter value |
|---|---|
| Backbone | ModernBERT-base (smoke) / ModernBERT-large (main) / mmBERT-base (multilingual) |
| Trainable | transformer body, marker offsets, projections, set head, scorer, coverage; frozen token embeddings |
| Readout width | `d_q = 384` (256 for smoke tests) |
| Set head | 2 pre-LN layers, width 384, 6 heads, no positions, zero-init output |
| Scorer | 2-layer GELU MLP on `[q; o'; q⊙o']` |
| Coverage | shared `b_cov`, `τ_cov` per primitive |
| Facts module | optional, ~3.5M, one 256-wide 8-head layer shared ×3 |
| Max input | 4096 tokens starter (ModernBERT up to 8192); measure validated context length |
| Precision | bf16 autocast, fp32 weights and optimizer state |

Measure and publish the validated context length (longest input where accuracy
stays within 3 points of short-input accuracy), as Kev does.

### 3.7 Training objective and optimisation

```
L = CE(q, y)                         # Choice; soft targets allowed
  + BCE + Brier on p(true)           # Noul
  + CE + lambda_rps * RPS(q, y)      # Score (ordered levels)
  + BCEWithLogits(g, c_y)            # coverage, open-set questions only
  + [facts auxiliaries]              # halting KL 0.01 + selector 0.5
```

- Log-loss is primary; the bounded quadratic term (Brier / RPS) keeps a few bad
  labels from dominating and encodes distance on an ordered scale.
  [NDM][Laya/Vega]
- Soft targets (human label distributions or teacher probabilities) are used
  directly. [InnerJev][Laya/Vega]
- **No reinforcement learning in v0.1.** With labels, direct proper scoring
  reaches the same optimum as RLCD without sampling variance: REINFORCE with
  reward `r_a = c_a − p_a` has expected gradient equal to minus half the Brier
  gradient; accuracy-only rewards (0/1) drive overconfidence. RL is for cases
  where only the observed outcome is available. Two replications agree: a
  policy-gradient recipe trailed CE by 2.5–3.0 points on biomedical encoders
  (reward normalisation inflated the score term 3.6–15×; an unbiased
  leave-one-out estimator recovered most), and REINFORCE lost 10.2 macro-F1 to
  CE on a 182M Turkish order-invariant model. [NDM 8.1][Laya/Vega 5.1][BiomedEnc][Ufakzeka]
- Optimizer: AdamW; two parameter groups (body ~2–3e-5, heads ~10× higher);
  5% warmup, linear/cosine decay; gradient clip 1.0; bf16; batch by token
  budget; early stopping on a fixed validation mix; restore best checkpoint.
- Shuffle question order and keep random subsets during training as a defensive
  check that the invariances hold.
- **Optional regularisers when contrastive pairs with certificates exist**
  (PACT): canonical-answer-space scatter of code logits; difference-in-
  differences margin on answer-flipping pairs (`softplus(m − d)`, m = 2 nats,
  offset-invariant); JSD permutation consistency between two renderings;
  evidence-necessity on the ablated context; earth-mover squared-CDF loss for
  ordinal fields. Weights (0.5, 0.5, 0.2, 0.3). In PACT accuracy was flat
  (84.6% vs 85.2%) while position flips fell (9.8% vs 13.8%), ordinal MAE
  fell (0.232 vs 0.311), NLL fell 26%. Treat as experiments, not defaults.
  [PACT]
- **Contextual temperature** alternative: `T(x) = softplus(a + b·ln C + c·ln(L/1000))`
  (C options, L prompt tokens), fitted by NLL; never changes argmax. [PACT]

## 4. Calibration, abstention and guarantees

1. **Temperatures per primitive and per option-count bucket** (`{2}`, `{3–5}`,
   `{6–10}`, `{11+}`; plus a bias for Noul), fitted by NLL on a held-out
   calibration set. A single global temperature made Laya's bucket-macro ECE
   worse (0.143 → 0.173); cross-fitted per-bucket temperatures reached 0.073
   with ~10 labelled items per bucket. Report pooled and bucket-macro ECE
   separately. [Recalibrate]
2. **Guards.** If the calibration set is separable, optimal temperature goes to
   0: bound it, report it as not identified. Do not let temperature sharpen
   predictions unless held-out NLL improves (InnerJev restricts T ≥ 1).
   [NDM][Recalibrate][InnerJev]
3. **Domain shrinkage.** Fit a domain temperature on real development data and
   shrink it in log space toward the synthetic/reference temperature with
   weight falling as the bootstrap uncertainty of the estimate grows; report
   both. [NDM]
4. **Prior shift.** Shift the coverage logit (or abstention option's log-odds)
   by `logit(π_prod) − logit(π_cal)` when the production rate of "no option
   fits" is known. Monitor predicted-label distributions with a chi-square
   test; SHIFT-Jev detects 95–99% of class-prior shifts that confidence-based
   detectors miss. Under shift, labelled recalibration beats label-free EM
   correction; decision fine-tuning was not uniformly better than the base
   backbone. [NDM][SHIFT-Jev][PrevalenceShift]
5. **Label-bias checks and corrections.**
   - *Two-call test:* render once with semantic labels and once with neutral
     labels; if answers change, the model is in the label-using regime.
   - *Null-state prior correction:* `p~(o_i|s) ∝ p(o_i|s) / p(o_i|∅)^α`
     (α = 1; cache the empty-state call). Helped label-biased checkpoints
     +3.9 to +7.5 points; damaged a definition-only model by 35 points — apply
     only after the test.
   - *Two-rendering disagreement:* flag items where semantic and neutral
     renderings disagree; on one model unflagged accuracy rose 0.742 → 0.892 at
     81% coverage for one extra call. Do not gate on confidence here; with
     contradicting labels confidence ranked errors the wrong way.
   [LabelsOverride]
6. **Selective thresholds** on real held-out data: split conformal sets per
   primitive at α ∈ {0.1, 0.05} with score `1 − p_y` (`{k : p_k ≥ 1 − q}`), and
   Learn-Then-Test for target error or omission risk. Vega's 90% sets covered
   89.0–90.3% on held-out items; point-estimate thresholds broke a promised
   95% bound in 147 of 190 evaluations while LTT kept it in all; naive
   thresholds exceeded target risk in roughly half of settings vs 7.8% for
   LTT. [Laya/Vega][RiskBudget][NoPromise]
7. **A probability is a statement about groups, not a guarantee for one item.**
   Audit per schema, per locale, under typing noise; never transfer a
   calibration claim across schemas. [Recalibrate][NoPromise][Survey]
8. **Abstain rule.** Act on the argmax only when the calibrated top probability
   clears the gate and coverage clears its threshold; otherwise
   `abstain: true` with the distribution. Gates use empirical or LTT
   thresholds, never raw confidence. Abstention thresholds drift because the
   coverage term weakly pins the score level; use a quantile threshold fitted
   on held-out data. [NDM][RiskBudget][Verdict]
9. **Optional supervised confidence calibration (Cora).** Group predictions by
   confidence bin and train confidence toward the empirical accuracy of its
   bin; lowered image/video ECE at 2B and 9B without RL. Fit on a held-out
   calibration split. [UniJev]
10. **Two uncertainties are not one.** Confidence conflates annotator
    disagreement with decision risk. For contested tasks decompose into parallel
    sub-questions and read their spread; recovered a human-disagreement signal
    the native confidence missed, but helped only weaker models. [TwoUncertainties]
11. **Fallback options are not a safety net.** Correct recognition of fallback
    need did not transfer to choosing the fallback; logically equivalent
    fallback rules gave different answers; explicit rejection options can fail
    even when recognition succeeds. Use the coverage head, not a
    "none/fallback" option. [Fallback]
12. **Answer-absent numeric questions need their own gate.** Hosted Jev rejected
    correctly only 7% of answer-absent arithmetic items while answering 99% of
    answer-present items; native Boolean verification reached 99%; a
    dev-fitted threshold raised rejection to 79% while keeping 97% of
    answer-present accuracy. Combine the facts exact path with a calibrated
    coverage gate; always include answer-absent arms. [ArithmeticReject]

**Mandatory evaluation disciplines** (details in §9 and Part II): permutation
flips = 0; question isolation; slicing invariance; `strict_luce` Luce checks;
state-only/options-only baselines near prior.

## 5. Data and curriculum

Training data classes (record provenance per row):

- **Hard public labels** recast to typed questions (classification, NLI, QA,
  intent, moderation). [InnerJev][TypedBench]
- **Human soft labels** where annotator distributions exist (e.g. ChaosNLI,
  Civil Comments, Measuring Hate Speech, STS-B). [InnerJev][Laya/Vega]
- **Programmatic synthetic data**: labels derived by code from a structured
  specification; text realized from the same specification, never the reverse.
  Unit-test labels against the policy; audit with a frontier LLM for
  unambiguity. [NDM][TypedBench][Beveridge]
- **LLM-teacher soft labels** for synthetic documents and relabelled corpora.
  In InnerJev's ablation teacher labels helped (+1.9 points); soft labels over
  hard made no measurable difference. Accept a teacher label only when the
  teacher's top option matches the label under two independently shuffled
  option orders; blend original and teacher targets 7:3. Teacher bias is
  inherited; more student data does not remove it, temperature calibration
  fixes scale, not bias. [InnerJev][Jeva][TeacherSupervision]

Hygiene:

- Exact and near-duplicate checks against every evaluation set (Beveridge:
  remove exact copies and 13-word shingle overlap ≥ 50%); never split families
  of near-identical cases between train and test; held-out templates, formats
  and rule wordings for generated tests. [Beveridge][TypedBench]
- Source licence gate: nothing whose terms forbid commercial use in released
  models. [Beveridge]
- Balance primitives and option counts; include long inputs and large option
  sets (up to 255); shuffle option order when rendering training examples.
  [TypedBench][Beveridge]
- Label noise: 20% symmetric noise costs ~3.4 points, 40% ~8.7; confusable-pair
  noise at 20% costs ~7.4 points and flips confidence from over- to
  under-confident. [RowsNoise]
- Shortcut audits: state-only / options-only classifiers must not beat the
  prior by 10+ points; option names must not leak into state; chi-square
  position-index check over shuffled orders. [TypedBench]

Curriculum (each stage starts from previous weights):

0. **Heads only** on the frozen body, so heads start reasonable. [NDM]
1. **Format**: public classification/intent/inference converted to the contract
   plus procedural generators for Choice, Score, Noul. [NDM]
2. **Reading descriptions**: synthetic requests routed through fictitious label
   sets, so no target label appears; teaches reading descriptions zero-shot.
   [NDM]
3. **Target domain**: domain data plus replay of earlier stages; reserve target
   nodes/labels never asked in training for measurement. [NDM]
4. **Final readings**: refit final linear heads on cached vectors with a small
   labelled development set, cross-validated; adopt only if a pre-registered
   test improves. [NDM]
5. **Long inputs and large candidate sets**, then a retention/replay stage.
   [Jeva][NDM]

Scale expectations: an encoder fine-tune reached 74.3% with 5% of a 2,818-row
pool, 84.8% with 50%, 86.9% with 100% (in-distribution generator); seed spread
at 20% was 1.6 points. Plan for thousands of labelled rows per domain; prefer
more data before architecture tweaks. [RowsNoise]

## 6. Inference, serving and optional tracks

### 6.1 Serving

- One request = one packed sequence (questions first, state last); outputs are
  distributions. All formatting in code.
- Cache the state block's keys/values across slices, tree descent or repeated
  calls; a follow-up question then pays only its own tokens. [NDM 4.6]
- Length-aware token-budget batching; measure p50 and p95, not only mean.
- CUDA graph replay and candidate-token projection only after an answer-level
  audit: in DFIP graph replay changed Clef's probabilities and confidence
  thresholds while preserving argmax; Decider got 2.47× and Clef 1.45× on short
  resident requests, but gains reversed under irregular arrivals. [DFIP]
- Count of forward passes per request is 1 regardless of question count; adding
  an option costs one gather + MLP (+ set head) after encoding. [NDM][Laya/Vega]
- Menu curation is a first-class lever: a 0.8B model over a curated 5-candidate
  menu reached 95.4% on CLINC150 while a 4B model over all 150 labels reached
  80.0%. [JevCascade]
- No trust in confidence alone: serve `probabilities`, `coverage`, `abstain`,
  optional `prediction_set`; thresholds belong to the caller's policy.
  [RiskBudget][NoPromise]
- Privacy: full probability outputs leak more than the chosen label; excluding
  the sensitive cause from candidates still allowed 62.85–75.35% recovery from
  full outputs vs 51.04–57.64% from the selected category alone; confidence
  fields can add leakage. For untrusted recipients return only the selected
  option + calibrated confidence, or quantized probabilities. [TupleBench]

### 6.2 Option-memory bank mode (`bank`, phase 2)

For large, recurring option catalogs (tools, intents, page elements):

- Encode each option **independently** of the request and store its vector plus
  projected keys/values per layer; the request gathers entries in current
  order and a small decision block lets the question/state attend to them.
  Cache key = (checkpoint, template, option text). [Jeva 3.1–3.4]
- Jeva's instance: one decision block, 8 heads, width 768, option memory
  `(u_i, {k_l, v_l})`, linear marginal cost in K; 13.37M trainable parameters
  on Qwen3.5-4B with rank-64 LoRA; 0% order flips. [Jeva]
- **Trade-off:** `bank` makes options request-independent (cacheable), so
  options cannot attend to the state. Joint mode (core) lets option tokens
  attend to state and question, which generally helps accuracy. Ship joint as
  default; `bank` for catalogs where reuse dominates.
- Evidence for the latency side: bi-encoders keep near-constant inference
  latency as candidate pools grow (candidate embeddings cached offline), while
  cross-encoders/constrained decoders scale with the pool; cross-encoders were
  most accurate across scales. [MetaEncoder]
- Visual candidates: forking from a cached encoded request so each candidate
  continues with the request (but never with other candidates) recovered 11–13
  of the 12–17 points independent encoding lost, invariance exact; letting
  candidates attend to each other gained nothing. So `bank` for
  request-conditioned candidates should fork from a cached request state,
  not encode candidates blind. [SeeingOptions]

### 6.3 Two-pass and test-time compute (off by default)

- **Runoff** (order-invariant second pass, no training): score each option
  alone -> keep a few candidates -> compare them in listings where each
  candidate takes every position. 0 answer changes under shuffling vs 9.3% for
  cyclic averaging; about equal accuracy, 3–4× faster with 20 options.
  [Runoff]
- **P(Yes) search**: frozen model rates a proposed complete answer by its
  probability of answering "yes" to "is this correct?"; search edits. 15× on
  logic puzzles; +4 to +13 points across four models (incl. Jev via API).
  [P(Yes)]
- **Thinking mode**: freeze a reader to generate scratch notes for hard items,
  then run the decision model with notes appended. Vega: JevBench-Open 65.4% ->
  81.4% at 45–50 s/item vs 25 ms, requiring separate recalibration (ECE
  0.05–0.10). For asynchronous, high-stakes use only. [Laya/Vega 8.9]
- Trigger only from calibrated uncertainty/coverage; evaluate cost/accuracy per
  request class. In JevCascade uniform extra passes bought calibration but
  almost no accuracy; confidence cascade beat re-asking at matched cost;
  deferral gains tracked actor confidence AUROC (rank corr 0.87).
  [JevCascade][SystemSwitch]

### 6.4 Trust mode (optional, for untrusted evidence)

For policy-controlled decisions where evidence may contain injected
instructions. [TrustJev]

- Keep trusted policy `P` and untrusted evidence `D` in separate blocks; each
  candidate appears twice (`C_k^A` policy-only, `C_k^D` with evidence) on one
  shared backbone. Attention: policy sees `P`; `C_k^A` sees `P` and itself;
  evidence sees `P` and `D`; `C_k^D` sees `P`, `D`, itself; no candidate sees
  another candidate. Logical positions assigned per context so evidence length
  never shifts policy positions.
- Policy score `a_k = A([p, u_k, p⊙u_k])`; evidence budget
  `β = B(K)·σ(G([p, mean_k u_k])) > 0`, both only from trusted inputs. Evidence
  correction `r_k = β·tanh(e_k − mean_j e_j)`; final `z_k = a_k + r_k`.
  Centering removes shift; budget bounds the move.
- Training: paired supervision (facts-preserving instruction insertions keep
  the answer; edits that change the correct answer change preferences) and
  authority supervision (policy dominates when sufficient; evidence decides
  when policy needs facts). 0.6B instance: best mean Balance over 14 baselines,
  95.77% vs 80.98% on authorization attacks.
- Separate mode/checkpoint; do not silently mix candidate duplication with the
  default attention mask.

### 6.5 Accepted-answer feedback and continual updates (phase 3)

- Store accepted/revoked decisions as bounded channels above a frozen scorer:
  identity evidence about recurring actions plus a directed preference; no
  scorer call, no backward pass. Jev-DLC: 44.83% user-macro accuracy on
  TCPA-Repeat, +2.43 points over Recent-4 replay, 56.07% after ≥2 feedback
  events. [Jev-DLC]
- Cheap domain attach: Vega's fitted per-question heads (PCA to 128 dims +
  multinomial logistic regression, ~6 examples, 5-fold validated, ~14 µs) and
  self-supervised port fits on unlabelled domain text (banking77 0.319 -> 0.853
  after attach + 2,000 labels). [Laya/Vega 9.1]
- Gain-gated adaptation: accept an update only if a held-out check shows
  significant gain without loss on earlier regimes; KL anchors and temperature
  scaling lowered ECE under shift from 0.289 to 0.087 in SHIFT-Jev; on its 4B
  model the conservative gate trailed baselines by 0.4–1.4 points — tune the
  gate. [SHIFT-Jev]

### 6.6 Decoder / looped track (optional)

If the encoder plateaus on accuracy and compute allows a decoder:

- Qwen3.5-class base + LoRA (rank 16–64) + pointer head / set-aware decoder
  readout as in Kev, OpenJev, Jeva, LEV; 0.8B–27B family. [Kev][OpenJev][Jeva][LEV]
- **Adaptive depth only on a natively looped backbone** (Ouro, Nanbeige4.2):
  one checkpoint read after every loop step, per-depth temperatures, stopper
  predicts agreement with the deepest readout (no labels needed; threshold at
  ≥ 98% agreement). Retrofitted loops on Qwen3.5-0.8B gave no gain (gates
  ~0.006). Do not bolt loops onto the encoder; this is a different backbone.
  [LEV][SanSi]
- GLiDE distillation recipe (if a reasoning teacher exists): remove causal masks
  on full-attention layers of a Qwen hybrid, blend teacher direct/post-thinking
  distributions when direct confidence < 0.8, train with 0.3 CE + 0.7 KL,
  progressive rounds + weight averaging. [GLiDE]

### 6.7 Formalizer and multi-step

- When the caller has no fixed option list, a separate small **candidate
  formalizer** generates and validates candidates; the decision model only
  selects among them. CALVIN-D: 11.8% -> 52.6% task success with a fine-tuned
  formalizer; 11% vs 46.5% for generic vs formalized poses. [Formalize]
- One-pass limits: a decision model cannot do what requires writing out
  intermediate steps; accuracy on records with 16 updates of one user falls to
  53–80%; it follows stale summaries and its confidence does not flag errors
  inherited from stale state. Pair with verification, retrieval, or a reasoning
  model. [What Can't Jev Decide]
- Research options: energy-landscape decision engine over a frozen reader
  (Vega); hidden-state veto for record-vs-observation conflicts (EVIGATE:
  probes AUROC 0.77–1.00, veto adds no forward pass, 0.04–2.0% latency).
  [Laya/Vega][EVIGATE]

### 6.8 Research extensions (later)

- **Ask-when-missing head (LAVOIR).** Append optional `missing information:`
  slot block with one `[MASK]` per candidate question; a 0.27M VOI head reads
  slot marker + decision features (top probability, top-2 margin, normalised
  entropy, m/255) and predicts the expected gain in the gold option's
  probability if that slot were answered, capped by `Gini(p)·σ(h)`. ABCD real
  conversations: +8.3 points where it asked vs −0.3 where it did not; 31 ms.
  [LAVOIR]
- **Numeric tree decoding (NumericJev).** Multiway decision tree over ranges
  for numeric output; 100-value grid in 2 rounds; range-normalised MAE 1.84%
  vs 5.18% direct selection. Training-free. [NumericJev]
- **Multi-teacher distillation.** Average labels from a decision model and a
  larger LLM teacher: +9.6 Elo over spending the same budget on the LLM alone
  in chess evaluation; in reranking Jev labels alone matched Qwen's.
  [MultiTeacher]
- **Alternative backbones:** T5Gemma encoder-decoder separating reading from
  judging (Bongard: 7.09B, 78.05% DecisionBench, 36 ms / 221 ms for 32
  questions) [Bongard]; environment-conditioned action encoder over candidate
  actions scored against an LLM's state (Dyad) [Dyad]; frozen speech+text
  encoders + 6.2M reader (ASOM: 20 questions in 13.1 ms) [ASOM].
- **Probabilistic observations inside deterministic authority.** Admit a
  model's field as an observation record `{true, false, unknown}` with a score
  (unknown denies); a deterministic sufficiency-checked contract decides, with a
  union-bound error budget. [ProbSensing]
- **Hierarchical routing via policy trees** (Jev-Guard: 93.72% safety accuracy,
  58 ms, 93.10% routing accuracy); **node-local candidates** for behavior trees
  (SharedKV-BT: joint accuracy 75% -> 94% on manipulation); **prototype-memory
  abstention** for open-set (RSAJEV: AUROC 0.91–0.99); **fast candidate
  reuse** (FastJEV: depth −44 to −46% retaining 94–98% of score); **unified
  heads** (Chinese Decision: letter logits + span head on one merged LoRA;
  retention costs 5.0–10.7 F1); **memory control plane** (Jev-Mem/Mnemon).
  [Jev-Guard][SharedKV-BT][RSAJEV][FastJEV][Chinese Decision][Jev-Mem][Mnemon]

## 7. Modes, variants and policies — what is what

"Several modes" was partly deliberate and needs discipline. Only a few things
deserve separate trained checkpoints; the rest are request flags, ablation
switches or caller policies.

| Thing | Kind | Decision | Status |
|---|---|---|---|
| `open_set` | per-request flag | caller says whether "none fits" is possible | always; no weight change |
| default core (`set_head` on) | core checkpoint | equivariant comparison among options of one question | default, if M3 ablations support it |
| `strict_luce` | checkpoint variant (no set head) | only for workloads needing IIA (dynamic catalogs, tools) | second checkpoint only if needed |
| `facts` | module | part of the core for numeric/tabular workloads | on/off is an ablation, not a user mode |
| `bank` | separate head/checkpoint | large recurring option catalogs | phase 2, only if cache hits pay |
| trust mode | separate checkpoint | untrusted-evidence deployments | phase 3, separate release |
| Runoff / P(Yes) / thinking | caller policy | second pass for uncertain, high-value items | outside the core model |
| decoder / looped track | separate track | if the encoder plateaus on accuracy | optional |

Rule: a per-request flag is not a mode; an ablation switch is not a mode. If
two options cannot share one set of weights, they are two checkpoints with
separate names and separate evaluation. Ship one default core first; add a
variant only when a measured use case needs it.

## 8. Size ladder and ultra-small options

Can brizolite be ultra-small? Yes, inside a declared task envelope. Can a
10–70M model be as strong as a large general decision model? Not on current
evidence.

| Class | Examples | Footprint / speed | Reported strength | Where it breaks |
|---|---|---|---|---|
| 10–20M | TinyDecide 10.4M (ELECTRA-small, 12 layers, width 256, 4-bit, 6.2 MB, JS/Python/Rust/ESP32); Bekko v0 17M (4M active, ~29 MB ONNX in browser) | ESP32-S3 Cardputer 1.1 s for 4 questions / 67 tokens; browser CPU | TinyDecide held-out tiers 82.2–92.4% on known types/new messages/numbers/contacts; 65.2% on unseen task families; ECE 0.02–0.15. Bekko 17M S1MB Task Avg 27.57 (gen 18.96) | NLI/two-step reasoning near chance; first 127 tokens; unknown instructions/domains; Decision Index 5.77 self-scored |
| 68–400M encoders | Bekko 68M/400M (Ettin-reranker init); Anarkali 150M web ONNX; Laya 421M; Von/Verdict ~395M; OpenDecider nano ~400M; GLiNER2.5-Decide 340M | ONNX/CPU; Laya ~33 ms T4; Bekko 400M 26,269 judgments in 133 s RTX 5090 vs ~59 min Jev API | Bekko 400M S1MB Task Avg 50.60 (Jev 59.59; 2nd of 23 by Borda, 30 Sep snapshot); generalization 54.48 vs Jev 96.27; 68M 40.46 / 32.48; fine-tuned Laya 76.6 on typed-decisions | zero-shot/generalization weak; fixed context; needs domain data; 400M is 9–20 points behind Jev on generalization |
| 0.4–0.8B | GLiDE 0.4B/0.8B (Qwen hybrid, non-causal full-attention, distilled from reasoning teachers); 0.8B decoder LoRA (Kev, OpenJev) | GPU or fast edge | GLiDE 0.4B beats every evaluated model of equal or smaller size on HF Decision Index | 0.8B decoders weak zero-shot on S1MB (~18–22 Task Avg) |
| 2–4B | Liquid d1-3B (8 ms RTX 4090, 30 ms M5 Pro, 50 ms Orin Nano), OpenJev-4B, Kev-4B, GLiDE 2B | consumer GPU | accuracy/price sweet spot for general decisions | still GPU-class vs 400M CPU |
| 27–30B | GLiDE 27B (71.52 hidden-set score, 2.0% ECE, 92.9 ms one GPU), Jev, Clef, Starlord | one big GPU / hosted | leaderboard top | not edge |

What moves the frontier down:

1. **Data, not parameters.** Bekko's author names diverse high-quality
   synthetic + public data as the main lever (~6.59M cases); TinyDecide used
   public tasks + ~62k real messages labelled by a 35B teacher + programmatic
   checks + distillation from an ensemble; GLiDE distills reasoning teachers.
   [Bekko][TinyDecide][GLiDE]
2. **Initialization.** At 68M, Ettin-reranker init beat Ettin-encoder on all
   three types (overall CE 0.718 vs 0.762). [Bekko]
3. **Distillation.** GLiDE removes causal masking from full-attention layers,
   blends direct/post-thinking teacher distributions when direct confidence
   < 0.8, trains with 0.3 CE + 0.7 KL, progressive rounds + averaging; five
   sizes 0.4–27B each beat equal/smaller alternatives. FunDM keeps ~99% of a
   frozen LLM's accuracy with a head over 24/36 layers and KL on unlabelled
   questions. Teacher bias is inherited. [GLiDE][FunDM][TeacherSupervision]
4. **Tiny architecture/export.** Shared-prefix attention (Bekko), question
   isolation and 16k vocabulary keeping every character (TinyDecide), 4-bit
   matrices, ONNX. [Bekko][TinyDecide]
5. **Specialization is a lever and a trap.** Curated menus (0.8B on 5 options
   95.4% vs 4B on 150 labels 80.0%); narrow fine-tuning cost 9–45 points of
   general decision competence in finance, recovered by mixed-corpus
   remediation; mid-scale 2B had best ECE 0.026 among 0.8B–32B rungs.
   [JevCascade][HonestSmall]
6. **Zero-parameter baselines first.** Fitted linear heads on PCA features
   (~14 µs, ~6 examples), TF-IDF/logreg, deterministic rules; graduate to the
   neural model only where they lose. [Laya/Vega][bmTiny]
7. **Cascade.** Small model answers confident cases; larger model or human
   handles the rest; gains scale with confidence AUROC. [SystemSwitch][JevCascade]
8. **Honest reporting.** Split in-envelope, new-wording and unseen-family
   accuracy; never quote a familiar-domain tier as general strength.
   [Bekko][TinyDecide]

**Implication for brizolite:**

- **brizolite-Nano** (~10–20M, distilled from larger rungs, 4-bit ONNX) for one
  declared envelope: short messages, fixed question families, 2–32 options,
  CPU/MCU.
- **brizolite-E** (100–400M encoder; ModernBERT/Ettin-class; our mask and
  coverage head) for local general decisions.
- **brizolite-L** (0.4–4B distilled decoder/encoder, home of the optional
  decoder/looped track) for near-Jev decisions.

Build the smallest by distillation from larger rungs, not from scratch; do not
promise Jev-level generality at 10–70M on current evidence.

## 9. Evaluation and improvement discipline

### 9.1 Suites and metrics

| Dimension | Tests | Primary metrics |
|---|---|---|
| Typed accuracy | Choice, Noul, Score across domains | accuracy, macro-F1, chance-corrected capability, exact/off-by-one |
| Calibration | held-out in-domain and per schema | ECE (pooled + bucket-macro), ECE / null-ECE, Brier + decomposition, NLL |
| Framing robustness | paraphrases, criteria variants, adversarial wordings | median accuracy, [min,max] range, JSD, flip rate |
| Order / option set | permute, add irrelevant/duplicate, remove | flip rate, switch rate, probability drift, switch-to-added rate |
| Question isolation | vary co-asked questions (2–20), order, count | answer change rate |
| Probability coherence | negation, option merge, threshold monotonicity | REP, BAT, MEA, LOG, CHO (pass within 0.05) |
| Exact probabilities | procedural gold distributions, equivalent renderings | TV error, representation sensitivity, cross-primitive consistency |
| Selective prediction | risk-coverage; abstain; handoff | AURC, coverage at ≤5% risk, actual vs target risk |
| Ordinal behaviour | severity ladders, 3/5/10-level rubrics | RPS, monotonicity, Spearman across rubrics, scale utilisation |
| Cost-sensitive value | asymmetric cost matrices | realised cost per 10^4 decisions; cost(argmax) − cost(Bayes) |
| Robustness | distractors, typos, homoglyphs, label noise, none-correct, prior shift | accuracy change, abstain/OOS AUROC |
| Label/name sensitivity | semantic vs neutral labels; name reassignment; yes/no vs 0/1 | flip rate, two-rendering flag, accuracy on unflagged |
| Fallback | fallback switching; equivalent rule definitions | paired fallback accuracy |
| Structured state | table/JSON rewrites, renames, reorder | decision change rate |
| Contrast pairs | items differing in one answer-flipping detail | contrast-group accuracy, pairwise ranking vs both-correct |
| Confidence sensitivity | deferral / cascade | AUROC of confidence; gain vs latency |
| Scale | K = 2–255 options; state 128–30k; many questions | accuracy, p50/p95 latency |
| Efficiency | resident and live timing, memory | p50/p95 ms, $/1000 decisions, VRAM |

### 9.2 Structural checks (must pass before any accuracy number is quoted)

- Permutation flips = 0 by construction (exact arithmetic).
- Removing/adding other questions must not change a question's answer.
- `strict_luce`: adding/removing an irrelevant option must not change relative
  probabilities of retained options; default `set_head`: report drift, do not
  claim Luce.
- Slicing options across sequences reproduces full-tree answers.
- State-only and options-only baselines stay near prior.
- Every hosted comparison uses the same questions and reports the harness.

### 9.3 How the architecture improves: dev vs test discipline

Tests do not choose the architecture; development experiments and pre-registered
gates do.

1. **Three roles for every dataset:** `TRAIN`, `DEV`, `TEST` (sealed). Generated
   suites split by templates, families and seeds; a public benchmark whose
   labels are public counts as `DEV` unless its confirmatory use was
   pre-registered before any score was read.
2. **Structural checks are unit tests, not tuning targets.**
3. **Every change is an ablation with a written hypothesis:** "Adding X improves
   metric M on DEV by more than delta (> seed spread) without regressing slice
   S." Change one thing; paired bootstrap / McNemar; ≥3 seeds for training
   changes; report every run including failures.
4. **Pre-register confirmatory runs:** before touching `TEST`, freeze the exact
   checkpoint, metric, comparison, success margin. Read `TEST` once per
   checkpoint family (or small pre-declared budget). If it fails, diagnose on
   `DEV`, fix, confirm on a fresh `TEST` split or a new pre-registered
   hypothesis. Never pick among checkpoints by their `TEST` score.
5. **Control multiplicity:** fresh DEV folds, held-out families, or split DEV.
6. **External leaderboards are rain checks, not training signals:** pin
   version/date/harness; submit sparsely; never tune templates to leaderboard
   items.
7. **Error analysis before new components:** bucket DEV errors (misread vs
   miscombined, option-set, coverage, label bias, length, language); fix the
   largest bucket.
8. **Calibration and thresholds** are fitted on DEV/calibration only; in
   deployment re-fit on fresh held-out windows with LTT.
9. **Promotion rule:** a variant ships only if it beats the default on DEV by
   more than seed spread and passes every structural check.

Reference numbers to reproduce before trusting the pipeline: NDM-style encoder
with block mask vs pairwise cross-encoder at equal compute; Prism-1 isolation vs
SCQ prompts (SCQ had 12–20% answer changes under one shuffle); Recalibrate's
global-vs-bucket temperature effect (0.143 macro ECE, global worsens to 0.173,
per-bucket 0.073).

### 9.4 Ablations to run (in order)

1. Attention structure: full bidirectional (no mask) vs pairwise cross-encoder
   vs prefix-tree block mask at matched compute. [NDM]
2. Set head on/off; order invariance, Luce/IIA, accuracy cost (~0.9 points on
   Gemma in Prism-1; block mask beat pair cross-encoder in NDM). [Prism-1][NDM]
3. Marker readout vs `[MASK]` probes vs mean pooling. [NDM][Laya/Vega]
4. `facts` off vs value features only vs full rule engine + recursive core +
   exact Noul path. [Beveridge]
5. Coverage head vs softmax with "none" option; open-set null AUROC. [Jeva]
6. Temperature: none vs one global vs per-type vs per-(type, K-bucket).
   [Recalibrate]
7. Loss auxiliary: Brier/spherical/RPS on top of CE; logit floor. [NDM][Laya/Vega]
8. Teacher labels on/off; soft vs hard; acceptance check on/off; teacher size.
9. LoRA vs head-only vs full body; LoRA rank. [InnerJev]
10. `bank` vs joint mode on catalog workloads: accuracy, cache hit rate,
    latency per new option. [Jeva]
11. Runoff / P(Yes) second pass for uncertain requests. [Runoff][P(Yes)]
12. Calibration transfer: synthetic -> real; shrink T; LTT vs empirical.
13. Option rendering: definition-only vs `label: definition` vs neutral codes;
    two-call test; null-state prior correction; two-rendering flag.
    [LabelsOverride]
14. Contextual `T(x)` vs per-bucket temperatures; Cora bin calibration.
    [PACT][UniJev]
15. PACT regularisers off/on when paired certificate data exists. [PACT]
16. Menu curation (full vs curated top-k), cascade vs uniform extra passes,
    fitted confidence threshold vs none. [JevCascade][JevAgentHarness]
17. Option-set semantics on our domain: `set_head` vs `strict_luce`, IIA drift,
    independent-scoring cost. [Prism-1][HostedIIA]
18. Joint mode vs `bank` for text and visual catalogs; fork-from-request vs
    blind option bank. [Jeva][MetaEncoder][SeeingOptions]
19. Quantile abstain threshold vs fixed; coverage head vs softmax "none"
    under answer-absent arms. [Verdict][ArithmeticReject]

### 9.5 Risks

- **Fresh preprints.** Every cited paper is weeks old, unreviewed; numbers are
  self-reported. Reproduce the cheapest invariants on our data first.
- **Calibration does not transfer** across schemas/locales/option counts; a
  single temperature hides opposite errors in different buckets.
- **Teacher bias is inherited**; distillation cannot fix a biased teacher; check
  against realised outcomes.
- **Data is the bottleneck.** Encoders are data-hungry; a weak-data model loses
  to a simpler baseline.
- **Set head breaks Luce.** For workloads needing option-set independence use
  `strict_luce` and accept the cost; do not mix claims.
- **Encoders vs decoders.** Decoders lead zero-shot accuracy but are 10–100×
  more expensive per call and scale poorly with options/questions; if the
  encoder plateaus, switch the core to the decoder track.
- **Multi-correct questions are unsolved.** Thresholds find ≥1 correct option
  in ~98% of lists but exact sets only 39–65%; identical duplicates get 17–79
  point gaps. Do not promise multi-select.
- **One-pass limits are real.** Wrong actions often follow correct reading but
  wrong combination of facts; multi-update state needs an external loop.
- **Labels and option names can dominate.** Use definition-only blocks, neutral
  labels, two-call test, two-rendering flags.
- **Not a guardrail by itself.** Open decision models scored 36–72% on
  allow/block; short log text or a misleading option name broke gates;
  deterministic code over parsed fields held 100%. Keep symbolic authority
  wherever a wrong answer is a security event.
- **Evidence and records are channels.** Natural-looking context flipped most
  initially correct decisions in one study; agent records can override
  observations. Use trust mode, adversarial arms.
- **Privacy.** Probability vectors leak more than the selected label.
- **Data scale.** A fine-tuned classifier overtook one hosted decision model
  with 100–250 labels on hate speech; a QLoRA adapter on Qwen3.5-4B overtook it
  with ≤2,500 labels on every tested dataset. Fund data, not just architecture.

## 10. Build order

| Milestone | Deliverable | Exit check |
|---|---|---|
| M0 | Harness: request format, prefix-tree packing, mask, logical positions; TypedBench-style generator; permutation/isolation tests; metric code | 0 flips; isolation and slicing tests pass; gold-free smoke set runs |
| M1 | brizolite-E baseline: ModernBERT-small/base, markers, scorer, CE; temperature per type | beats chance on generated suites; pooled/bucket ECE reported |
| M2 | Coverage head + open-set Noul + conformal/LTT thresholds; `facts` module | null AUROC; coverage near nominal; risk ≤ target under LTT |
| M3 | Data engine + curriculum + teacher-distilled synthetic; narrow-domain fine-tune; `set_head` on/off | beats M1/M2 on held-out domain at equal data; ablations 1–8 recorded |
| M4 | `bank` mode, KV cache, batching; DFIP-style serving audit | cache hit and latency curves; answers unchanged under caching |
| M5 | Optional: trust mode; decoder/looped track; second-pass policies; feedback channels | all structural checks still 0; mode-specific guarantees measured |

For compute and teachers see [TRAINING.md](TRAINING.md): Kaggle 2×T4 ~30 h/week,
Modal Starter $30/month credits, Azure for Students $100, Colab as backup;
teacher labels through the existing OpenCode Go subscription — `jev-1.14`
($0.042/1M input, decision endpoint, script-friendly), `gemini-decision-1/2`
and `gpt-6-luna-decision` ($0.10/1M) for agreement, `deepseek-v4.1-flash`
($0.15/1M input; $100/month Go usage limit) for synthetic content and hard
cases rather than bulk probabilities; free chat models are usable only inside
OpenCode and mostly train on requests (no private data).

---

# Part II — All findings from the papers

Full reading ledger with per-paper "adopt / reject / caveat" notes is in
[PAPERS.md](PAPERS.md). This part is the consolidated evidence record behind
Part I. Numbers are the authors' own; none was replicated here.

**Coverage.** The Rafe & Das survey ledger has 248 entries: 240 arXiv papers
and 8 non-paper pages. All 248 titles were screened; abstracts of all 240 arXiv
entries were fetched; ~149 full abstracts were read (24 first-pass papers + 107
second-pass candidates + 18 more), the rest keyword-scanned (they are
application/evaluation papers, §H8). Methods were read in full for Jeva, Prism-1,
NDM, Beveridge, Laya/Vega, TrustJev, LEV, InnerJev, PACT, LabelsOverride,
LAVOIR, SanSi, parts of UniJev and GLiDE, and selected sections of others.

## A. Core architecture papers

**A1. Jeva: System One Models from First Principles (2610.18773).** Independent
encoding of `(type, question, state)` and of each option; option memory stores
`(u_i, {k_l, v_l})`; one decision block (L=1, 8 heads, width 768, SwiGLU) where
the state cross-attends to option keys/values with learned temperatures while
option vectors stay fixed. Coverage: `ρ = σ((max_i s_i − b_cov)/τ_cov)`,
`p_null = 1 − ρ`, `p_i = ρ·q_i`; Prop. 2 shows adding options below the max
leaves ρ unchanged whereas a softmax null over K identical options depends on
log K. Joint loss `BCEWithLogits(logit(ρ), c_y) − Σ y_i log q_i` (Eq. 9).
Set-dependent scoring can reverse A/B preference when rivals change (deliberate
IIA violation). Results (Jeva-4B on Qwen3.5-4B, rank-64 LoRA, 13.37M new
params): 0% order flips; Noul Brier 0.0184 vs Jev 0.0342; Score MAE 0.2315 vs
0.3744; Typed average 78.30 vs 74.10; BANKING77 K=8 92.05 vs 86.14; MASSIVE
K=8 91.09 vs 84.63; Mind2Web task 79.99 vs 66.26. *Gave:* coverage head + joint
loss, option-memory bank mode, "no order-consistency loss needed" argument.
*Limit:* set dependence breaks Luce; keep it only as an explicit mode.

**A2. Prism-1: Position- and Rival-Independent Scoring (2610.22066).** Order
invariance + Luce's axiom hold in every context iff
`R(o) = exp(s(x,q,o)) / Σ exp(s(x,q,o'))` with scores depending only on state,
question and that option. Layout: shared context at positions `0..P-1`; each
option is its own block at position `P`, counting up inside itself; blocks see
context and themselves, never other blocks; score =
`log P(yes|h,b_k) − log P(no|h,b_k)`; LoRA + CE, no order augmentation. SCQ
changes 12–20% of answers under one shuffle; an added irrelevant option steers
4–34% of decisions; letting options attend to each other costs 5.2/2.9 points;
bidirectional prompt answers 23%/20% untrained vs 68% for isolated blocks;
answer slot preserves axioms at ~equal accuracy; a gated cross-option channel
at 4% strength still moved 0.7–1.0% of answers on option addition, gaining
nothing. Cost of the axiom: −0.9 points on Gemma, level on Qwen. *Gave:*
isolation in mask/positions, `strict_luce`, option-add/shuffle tests.

**A3. Narrow Decision Models (2610.25553).** Prefix-tree serialization
(`state → question → option`) + single bidirectional ModernBERT-family encoder
under a block attention mask with logical positions (siblings share positions
and cannot see each other). Markers are reserved unused vocab entries with
trainable offsets (init to mean "Option:", "Level:"); embedding table frozen;
110M body + 6.4M new params against 197M frozen embeddings. Heads from block
marker hidden states; question vector projects `[h_S; h_Qi]`; 2-layer pre-LN
transformer **set head** (width 384, 6 heads, no positions, zero-init); separate
adequacy reading before the set head; Noul from instruction+state. Calibration:
sum of two strictly proper rules (log-loss + Brier/RPS); temperature per
primitive + Noul bias; separable-set guard; domain temperature shrunk in log
space; abstention prior shift `logit(π_prod) − logit(π_cal)`; LTT/conformal for
real data. Proof: REINFORCE with `r_a = c_a − p_a` = half the negative Brier
gradient; direct scoring reaches the same optimum without variance; accuracy
0/1 rewards overconfident. Curriculum: heads frozen -> format/public ->
fictitious label sets (description reading) -> target domain + replay -> refit
linear heads. Data rule: labels by code from a specification; text realized
from it. *Gave:* the core tree/mask/positions/markers/set-head/curriculum.
*Deviation:* drop question-index slots (to keep strict isolation); physical
order questions-first.

**A4. Beveridge (2611.18655).** ModernBERT-large (394.8M) + 3.5M decision
network = 398.3M. Questions/options placed before the 4096-token document so
they are never truncated. Typed value features: money/date/time/number parser;
22 features per value (one-hot kind, signed log magnitude, date ordinal, 16
Fourier features), zero-init projection added to token embeddings. Exact facts
from a rule engine (`cmp, pair, sum, count, window, run`; 8 numeric features,
kind, exact bit/count; no learned params). Decision network: evidence attention
over the document; one transformer layer (width 256, 8 heads) applied 3× with
shared weights + gated updates + halting head; halting-weighted mixture of
per-step distributions; exact yes/no path selector over fact bits; option scorer
`MLP([z; o; z⊙o])` + numeric operator term; temperature per question type.
Loss: CE at each step weighted by halting probabilities + `0.01·KL(halting ‖
geometric prior)` + `0.5·selector loss`. Two rounds (18,060 then 8,084 steps);
13-word shingle ≥ 50% contamination removal; non-commercial sources excluded.
Results: 93.0% ops-document benchmark vs 91.1% best of five LLMs and 87.9%
commercial System One API; ECE 0.029; 76% auto-handed at 95% accuracy; 4.9 ms
H200, 60 ms 14-core M4 Pro CPU. Pro-C adapts Gemma 4 26B-A4B with LoRA
(11.49M params), >26 options via tournament; Pro-C-Web raises browser step
accuracy 49.4% → 98.2% on unseen site types. *Gave:* `facts` module, question-
first layout, recursive halting core, exact yes/no selector, scorer form,
contamination/licence hygiene.

**A5. From Laya to Vega (Preprints 202611.0781).**
*Laya:* 421M ModernBERT-large / 322M mmBERT-base. Sequence `[CLS] <type>
question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 … [SEP] <state> [SEP]`;
`[SEP]` partition boundaries reduce prompt injection; `[MASK]` before each
option is an attentional probe; options `label: description`, capped 48 tokens,
head budget 192–256. Head: type embedding + 2-layer pre-LN transformer encoder
(d/64 heads, 4d FFN, 0.1 dropout; 26.5M at d=1024), MLP scalar per option;
temperature per (type, K-bucket {2},{3–5},{6–10},{11+}). Parallel layout (shared
option position ids, options cannot see each other) exists but unused. RLCD:
reward = log score (floor ln 1e-4 = −9.21) + 0.5·spherical − 1[Score]·RPS;
Gaussian logit perturbations G=8, σ annealed 1.0→0.3, group-mean baseline; no
supervised term in base; lr encoder 3e-5, head 3e-4.
*Vega:* frozen reader (0.8B–27B) + 14M–31M dynamical decision engine. World
latent 256-d (state only), question probe 64-d + type embedding, final-token
impulse 64-d; MLPs emit particle position `z0`, momentum `p0` in 64-d. Each
option = Gaussian well (centre `c_k`, depth `a_k` log-clamped [−4,4], width
`0.3 + softplus`); Score wells lie on a learned 1-D rail; potential
`U(z) = 0.5·κ‖z‖² − Σ a_k exp(−‖z−c_k‖²/2σ_k²)`, init κ=0.05; diagonal
state-space thermostat (32 modes 0.5–4.0) emits step size (max 0.5), damping,
bounded force `0.1·tanh`; damped symplectic Euler ≤12 steps, early exit;
Boltzmann occupancy readout; integrating beats reading z0 by +0.7 points;
Lyapunov loss keeps dissipation. Supervised training on cached features (4B
engine: 2,930 steps, 4.7 min inside 2.8 h wall). Thermal temperature conditioned
on `log(1+KE)`, `log(1+dist to nearest well)`, `step/12`, `log K`; NLL 0.3876 vs
0.3960; split conformal 90% sets cover 89.0–90.3%; abstain threshold; `unbound`
OOD flag fired on 71% of normal banking77 rows (not a validated detector).
Results: ECE 0.010–0.021 across readers on 50,676 held-out records; 76.5/79.1/
81.1% (0.8B/4B/27B); thinking mode 2-pass 65.4 → 81.4% JevBench-Open at 45–50
s/item; fitted heads (PCA-128 + multinomial logreg, ~6 examples, 14 µs);
banking77 0.319 → 0.853 after domain attach + 2,000 labels. *Gave:* type×bucket
temperatures, conformal sets, fitted heads/attach, thinking-mode caveat,
energy-engine research track; *limit:* zero-shot Laya weak (36.2% on
typed-decisions; fine-tuned 76.6), multi-error failure, context 512–8192.

**A6. TrustJev (2610.34826).** One shared backbone; trusted policy `P` and
untrusted evidence `D`; each candidate twice (`C_k^A` policy-only, `C_k^D` with
evidence). Attention: policy sees `P`; `C_k^A` sees `P`+self; evidence sees `P`+
`D`; `C_k^D` sees `P`,`D`+self; no candidate sees another; per-context logical
positions so evidence length never shifts policy positions. Policy score
`a_k = A([p,u_k,p⊙u_k])`; evidence budget `β = B(K)·σ(G([p, mean_k u_k])) > 0`;
evidence features `d_k = 0.5·d_pool + 0.5·d_ctx`;
`t_k = W_e[p,u_k,d_k]+b_e+W_x(p⊙d_k)`, `e_k = v_eᵀ GELU(t_k)+b_e'`; centered
`r_k = β·tanh(e_k − mean e)`; `z_k = a_k + r_k`. Training: paired supervision
(facts-preserving instruction insertions keep answer; answer-changing edits
change preference) + authority supervision. 0.6B: best mean Balance over 14
baselines; 95.77% vs 80.98% on authorization attacks. *Gave:* trust mode,
marker escaping, "untrusted text is a bounded correction, never policy".

**A7. Runoff — Consider, Then Choose (2610.18233).** Order dependence grows
with K; cyclic-shift averaging changes 9.3% of answers; most flips occur when
uncertain among top few even if listwise looks confident. Runoff: score each
option alone -> keep few -> compare in listings where each candidate takes
every position; two passes, training-free, order-invariant; 0 changes vs 9.3%
for cyclic averaging; about equal accuracy; 3–4× faster at 20 options; wrapped
around 8 models removes order dependence on 5 benchmarks (cyclic up to 15.4%).
*Gave:* optional second-pass policy; measure order dependence separately.

**A8. LEV (2610.20951).** Pointer head `z_k = (W_K h_k)ᵀ(W_Q h_dec)/√d_p`,
`p = softmax(z/T)`; `<decide>` token; block-causal mask. Native looped
backbone (Ouro, Nanbeige4.2) run R=4 times; shared pointer head and LoRA read
after every step; loss averaged over steps at T=1; fitted T per depth; serving
at depth k costs ~k/R. Stopper per depth predicts agreement with deepest
readout (`1[ô^(k)=ô^(R)]`) from top prob, margin, entropy, answer equality, KL,
prob change, log K, k; logistic regression per depth; fitted without labels;
threshold for ≥98% agreement. On-demand depth saves 15–24% compute at <1 point
accuracy cost; 2.6B goes 63.2% (depth 1) → 76.2% (depth 4) on JevBench; 1.4B and
3B are 5.4–8.8 points above dense models at equal <50 ms latency. Negative
result: retrofitted loops on Qwen3.5-0.8B (ReZero gates 8–15, rank 16) gave no
gain (gates ~0.006). *Gave:* decoder/looped track; agreement-with-deepest as
uncertainty.

**A9. P(Yes) (2610.25474).** Test-time search on frozen decision models: show a
proposed complete answer, read probability of "yes" to "is this correct?",
search edits. 128 logic puzzles, Qwen3.8-27B: 2 → 30 perfect puzzles; per-blank
accuracy 27.8 → 48.5%. On 47 shared puzzles +4.0 to +13.0 points across
StartLux Instant, Perplexity Decider, Clef, Jev. *Gave:* optional second-pass
policy.

**A10. Releasing the Inner Jev (2610.17205).** Zero-shot letter readout: JSON
state/question/options labelled A–P, softmax over letter-token logits at the
last prompt position. Head correction `z = W_0 h + A·std(h) + b` (`std` fixed;
A,b zero-init; Gemma logit soft-capping c=30). LoRA rank 32 on all
attention/MLP projections; lr 2e-5 LoRA, 1e-4 head; 400 steps of 65,536 tokens;
400 steps; options shuffled during training; no RL/aux losses. Data 417,825
questions; Gemma 4 31B zero-shot Capability 79.6 vs Jev 80.1; trained 84.4
(+4.8), JevBench-Open 80.1, held-out 7-set macro 89.0 vs Jev 88.0; ECE 0.047 vs
0.066. LoRA drives gains (head-only 78.9 = no gain over zero-shot; LoRA-only
84.9); instruction tuning essential (base Gemma after training 70.3); teacher
labels +1.9; soft vs hard no measurable difference; LoRA ranks 16–128 similar;
order-invariant encoding and alternative losses no clear benefit on
Qwen3.5-4B. Temperature per type on 3,884 held-out questions; restrict T ≥ 1;
Gemma zero-shot T 6.0 choice, 7.2 yes/no; raw readout overconfident. *Gave:*
cheap strong baseline, LoRA recipe/hyperparameters, T guard, teacher-label
evidence. *Limit:* 16-option cap for letter readout, no isolation.

**A11. Intern-Decision (2610.22131).** 0.8B/2B/4B multimodal models; masked
decision fields inside an assistant JSON skeleton; one placeholder per field;
ground-truth symbols only in supervision; all fields in one causal pass using
native LM head. 4B: 90.02% over 7 suites vs Jev 88.74; 44.16 ms for 3 fields on
RTX 4090 (~33–34 ms small). Temperature scaling Brier 0.628 → 0.550, ECE
0.213 → 0.089. Confidence handoff 82/111 → 97/111 routing 42 items. *Gave:*
alternative readout pattern; no separate head is mandatory.

**A12. FunDM (2610.17175).** Label-free KL distillation from a full frozen LLM
into a small head over the first 24 of 36 layers (skip LM head); one pass reads
question + all options. 75.0% vs 75.7% full model over 8 benchmarks (~99%);
1.56–1.57× batched vLLM throughput; ~1/3 lower peak GPU memory. *Gave:* cheap
distillation baseline.

**A13. System X (2610.25456).** Adds `REPLY_WITH_TEXT` option to LLM-as-Jev
readout; when it wins or confidence is low, same model continues from decision's
KV cache (no re-prefill). Qwen3-0.6B LoRA: JevBench flat (55.4 → 54.5%,
p=0.87), ECE 0.292 → 0.169; Bitext routing 98.3%; cache reuse saves 15–37%
latency on M4 Pro; v4 (Qwen3-1.7B) 55.0 → 61.0, latency savings 17–39%.
Failure modes: state conflicts, unsupported reply details. *Gave:* hybrid
decision+reply pattern for later; rejected for v0.1 contract.

**A14. Note only:** Geometry-Calibrated Conformal Abstention for LMs
(2604.27914) seen as prior art title; not consumed.

## B. Training, calibration, data

**B1. Teacher Supervision, Fixed Representations and Calibration (2610.26797).**
Student inherits teacher bias; more student data does not remove it and
agreement with the teacher does not reveal it. Fixed representation reduces
risk only below an explicit sample-size threshold. In a probit model temperature
scaling removes all excess risk only when the teacher's coefficient has the
right direction; otherwise residual remains, invisible to calibration
diagnostics. Under Luce's axiom candidate scores are coherent across refinements
of an event iff they aggregate by log-sum-exp. Real case: 231,521 CFPB
complaints; student on teacher probabilities ends at teacher's decision cost
while student on outcomes goes 8% below; 30B zero-shot remains worse than
teacher after recalibration; departs from coherence by 17.5 decibans.

**B2. Recalibrating a Typed-Decision Model in an Afternoon (2611.16499).**
Laya held-out: pooled ECE 0.073 but bucket-macro ECE 0.143; 12-option bucket
overconfident +0.22, 3–5-option bucket underconfident −0.05 (cancel).
One global T made pooled ECE worse (0.173); cross-fitted T per bucket brought
macro-ECE to 0.073 (0.078 over folds), 0.089 with 10 labelled items/bucket,
0.099 holding out one of 7 eval sets. Confidence-only maps (Platt, histogram,
isotonic) need ≥20 (Platt) to ~320 per bucket to approach temperature. Gate at
10% error answers 46.3% at 10.5% error vs 6.9% on published confidences; one
cut-off per bucket on published confidences already answers 45.4% — most gain
is separating buckets. Stored 12-option T 0.1006 was clamped to 0.5 at runtime.

**B3. How many LLM-labelled rows does a decision encoder need (2611.16498).**
Laya ModernBERT-large on 2,818-row pool, 1,065 held-out in-dist: 69.4% base →
74.3% (5% rows) → 84.8% (50%) → 86.9% (100%); plateau not pinned; seed spread
at 20% rows 1.6 points. 10% symmetric label noise: no detectable change; 20%
costs 3.4 points; 40% costs 8.7; 20% confusable-pair noise costs 7.4 and moves
model from over- to under-confident. At full size Laya +0.9 points over TF-IDF;
at 5% rows +21.1. One generator, one backbone, mostly one seed.

**B4. Calibration and Risk-Budgeted Decisions with System One Models
(2610.19811).** Binary decisions without human deferral; conservative default
when uncertain; control false-omission risk in auto-action subset. Six datasets
(moderation, safety, reranking): naive threshold selection exceeds target risk
in roughly half of settings; Learn-Then-Test in 7.8%. A probability-like
interface is insufficient for deployment guarantees.

**B5. SHIFT-JEV (2610.34329).** Risk score from uncertainty, format and
option-consistency; certified abstention thresholds via LTT; drift and
label-shift detectors (chi-square on predicted labels detects 95–99% of
class-prior shifts); updates accepted only under expected-gain gate. 10 shifted
environments, Qwen3-0.6B/4B, 3 seeds: KL anchors + T scaling lower ECE 0.289 →
0.087. At 10% target risk, learned uncertainty exceeds target in 3–5 of 27
env-seed tests vs 5–15 for max-probability with same certification and 9–14 for
conformal sets; drift routing changes little. Continual adaptation reaches
70.5% on Qwen3-0.6B (above replay/LwF/EWC/fine-tune) but on 4B gate trails by
0.4–1.4 points.

**B6. PRDO — Post-Rationale Distribution Optimization (2609.38850).** Apply a
proper score to the single-rationale answer distribution after each sampled
rationale; no target rationales or confidence labels. 0.6B–3.8B models on
MMLU-Pro: improves Brier, error ranking, secondary accuracy vs budget-matched T-
scaled GRPO; oracle coverage rises; gains transfer. Better selective ranking can
coexist with lower full-coverage accuracy. *Relevant if RL/post-training is
added later.*

**B7. Jev-DLC (2610.31521).** Accepted/revoked decisions stored as bounded
channels above a frozen scorer: evidence about recurring action identity + a
directed preference; no raw history, no scorer call, no backward pass. TCPA-
Bench: 44.83% user-macro accuracy overall (+2.43 over Recent-4 replay); 56.07%
after ≥2 feedback events (+7.54 margin).

## C. Systems / inference

**C1. DFIP (2610.36804).** Study on PPLX-Decider, Liquid d1-3B, Clef-Flash,
GLiNER2.5-Decide: selective CUDA graph replay, candidate-token projection,
schema-compatible length-aware batching. Short Boolean resident speedups: 2.47×
Decider across 5 containers, 1.45× Clef across 4/5 (5th fails preflight);
Liquid tied with released compilation; graph replay supplies most eager gain;
projection alone adds little; length-aware batching 1.40× faster than compiled
native FIFO on a diverse trace but worse p95. Clef under graph replay changes
scores, probabilities and serving confidence thresholds (audits 3,024 decisions
each preserve all 1,112 choices).

## D. Limits, semantics, safety

**D1. What Can't Jev Decide? (2610.24929).** One-pass models find/select
records up to 20k tokens and 64 options; accuracy falls to 53–80% at 16 updates
of one user (similar records interfere); follows stale summary; answers 97.5% of
items a reference LLM solves in one forward pass but only 74% of the rest;
confidence flags own errors but not errors inherited from stale input; explicit
or trained handoff did not catch stale-input errors; open replicas share limits.

**D2. When Multiple Choices Are Correct (2610.29217).** Jev, Liquid d1, GPT-6
Luna Decisions on MetaTool, HotpotQA, ECtHR: thresholds select ≥1 correct in
≥98% of lists but exact-set accuracy only 39–65%; lowest-ranked valid option
gets 55–72 points less probability than the highest; five identical copies give
17–79 point mean max–min gaps. ChaosNLI: when two labels' vote shares differ by
<10 points, model probabilities differ by 67 points on average.

**D3. Claim Laundering / EVIGATE (2610.25947).** Android, ALFWorld, WebShop
paired states varying observation, logged action, explicit success claim.
Records dominate commitment decisions; after claimed-but-failed steps models
still stop/advance/purchase in 53–100% of cases. Linear probes on intermediate
hidden states distinguish success from failure (AUROC 0.77–1.00); later layers
carry more record influence. EVIGATE veto needs no extra forward pass (0.04–2.0%
latency): +18.7 points live ALFWorld, +5.0 WebShop, +5.1 phone simulator;
offline-calibrated gates did not transfer to live trajectories.

**D4. Learning to Formalize (2610.36595).** Small candidate formalizer trained
on teacher-generated lists constructs validated alternatives from task context;
frozen decision model selects. CALVIN-D: 11% success with generic motions vs
46.5% with DeepSeek V4 Flash pose candidates (Jev 1.13.0); six-arm evaluation
≤52.6% with fine-tuned formalizer vs 11.8% without; end-to-end 2.09 s vs 3.67 s
Qwen3.5-27B.

**D5. Confidence Is Not a Promise (2610.36311).** Laya (5 checkpoints) vs Jev
1.13 across 190 exchangeable evaluations: point-estimate threshold breaks a
promised accuracy bound in 147; LTT keeps it in all; Beta lower-bound decides
more items on average in 128, fewer in none, without guarantee. Jev calibrated
in English keeps a 95% promise in 8 of 51 locales. Typing noise breaks a
clean-text promise; noise augmentation raised noisy accuracy with no clean loss
(exploratory). Fine-tuned Laya needs 250–8,000 labels to match Jev and does not
on LIAR2. Under drift, Bayesian retraining claim fails; re-qualifying
thresholds each window keeps the promise more often. On M3 neither decider beats
a constant. Confidence separates right/wrong with AUROC 0.80–0.96 but does not
select faithful explanations.

## E. Benchmarks and evaluation

**E1. TypedBench (2610.11392).** Seven policy-led programmatic generators
(support tickets, phishing email, RAG relevance, log triage, policy compliance,
guardrail intent, multilingual tickets); nine suites A–I: calibration,
wording robustness, scale (K 2–255, state 128–30k), robustness (distractors, 5%
label noise, 2–5% typos, Cyrillic homoglyphs, none-correct, prior shift),
co-asked questions (2–20), ordinality, yes/no coherence, routing, cost value.
Metrics: ECE (15 bins), **ECE / null ECE** (expected ECE of a perfectly
calibrated model with same confidences), smooth calibration error, Brier with
Murphy decomposition, NLL floor 1e-4, risk–coverage/AURC/coverage at ≤5% risk,
exact/off-by-one, MAE, QWK, RPS, monotonicity, Spearman across rubric sizes,
realised cost per 10^4 decisions vs Bayes policy, latency. Findings: hosted
model follows policy but is wording-sensitive and systematically underconfident;
under asymmetric costs using its probabilities can be worse than top-answer;
decoders route exactly but slow as options/questions grow; encoders least
accurate on policy questions and degrade with more options.

**E2. Evaluating and Benchmarking the System One Model Jev (2609.37647).** Jev
1.13 zero-shot on 37 datasets (346,009 requests, <$10) vs Qwen3.8-27B and Gemma
4 E4B scored via option probabilities: Jev beats Qwen on 27/37, Gemma on all
37; 95–99% on IMDB, SST-2, HellaSwag, ARC. All degrade on low-resource
languages, fine-grained/noisy labels, rubric judgments; binary thresholds need
tuning (UNFAIR-ToS micro-F1 0.50 → 0.75); probes rule out shallow memorization
but not memorized QA pairs. Sequential decisions: 35% ALFWorld unseen tasks,
42% TextWorld (90 games), 21% BabyAI-Text, optimal blackjack 90%, repeats no-
effect actions; Qwen completes more ALFWorld/TextWorld (54.5%, 51.1%) but shares
failures.

**E3. System One Decision Models: A Survey (Rafe & Das, 29 Oct 2026).** 379
original open implementations, 248 graded studies, 3,519 extracted values.
Regularities: (R1) the contract travels, robustness to option names belongs to
each checkpoint; (R2) calibration belongs to model + task together — audit per
schema; (R3) escalation saves money only when confidence ranks errors AND the
price gap to the stronger model is wide.

## F. Non-paper references opened

**OpenJev / wev** (github.com/alanhuangyoo/OpenJev; Zenodo
10.5281/zenodo.22941164). Qwen3 backbone with vocabulary head removed, LoRA
merged, pointer head scores options against question; questions isolated;
interface distillation from live agent requests with LLM-judge filtering (36%
of DONE claims rejected). OpenJev-4B ECE 0.013, 73.1% step success (153 live
tasks 39–41/153), 10–40 ms general decision / 184 ms browser step on RTX 5090;
1.7B 10 ms / 91 ms; English only, rare operations, premature DONE unless
thresholded.

**Kev** (github.com/jaredpalmer/kev). Qwen3.5/3.8 base; LoRA + pointer head;
0.8/4/9/27B; rank-16 LoRA + pointer head on Qwen3.5-4B (32 layers: 24 Gated
DeltaNet + 8 full attention, width 2560, third-party summary); fitted
temperature per checkpoint (1.32–2.41); validated context 8,192 (27B 65,536);
Decision Index held-out 23.3/38.0/41.0/52.3 vs Jev 54.0; Brier new sources
0.481/0.269/0.289/0.225 vs Jev 0.211; 10.9k stars.

**Jev's Architecture Unmasked** (archerhume.com, 10k API probes). Shared-state
prefill, isolated question branches, direct probability readouts; speculative
reconstruction, not measurements.

**Cloudflare Clef** (blog/docs). Qwen3.8-27B + joint schema head (small
transformer routing state evidence to each question -> one logit per allowed
option); 64k context; multimodal; Apache-2.0; Clef-flash 9B; Clef-2 57B on
Qwen4-35B-A3B; median ~38.8 ms self-reported for flash.

**Liquid AI d1** (blog). d1-3B on LFM2.5-VL-3B; d1-omni-600M on LFM2.5-Encoder-
350M; 8 ms RTX 4090, 16 ms Jetson Thor, 26 ms Orin, 30 ms M5 Pro; Decision
Index 48.57; LFM Open License (not Apache).

**JevBench** (benchmarkheaven.com/jev-models + methodology v1.8.41). 399
systems, 334 Jev-class; Capability = mean(Intelligence, Calibration); Composite
= weighted harmonic mean (Intelligence, Calibration, Speed, Cost) with penalties;
cost $/1000 decisions; p50/p95 latency; self-hosted estimate `2×p50 + 150 ms`;
Jev-class caps 2× cost and 2× latency vs Jev 1.5. Top open decoders:
Starlord-27B-v2.4, Strands Decider v2 31B, Torchcast Decision 31B v1.0 within
noise of Jev 1.16.0. (Dec 2026 S1MB board: 219 entries, top
superion-s1-v6-int4e-vllm-kv1 77.5; pplx-decider-v1.2 72.8.)

**JevBench coherence tests** (jevbench.github.io). 50 metamorphic relations,
12,000 frozen tests, 12 domains; 5 dimensions REP/BAT/MEA/LOG/CHO, pass within
0.05 probability units; 21 open models. Leader Open-Jev-9B 83.9; most models 100
on BAT but ~50 on MEA and 65–100 on CHO; Laya 56.5–63.9.

**Sys1Cal-v1** (github.com/little-g-ai/Sys1Cal-v1). Procedurally constructed
items with exact gold distributions rendered in equivalent forms (direct,
counts, scaled counts, ratio, table, nested JSON, prose, distractor); metrics:
probability recovery, TV fidelity, representation sensitivity,
cross-primitive consistency (Noul/Choice/Score).

## H1. Second pass: new architecture and method finds

**LAVOIR (2609.30706).** Adds an optional `missing information:` slot block:
one `[MASK]` per question the model could ask, next to the option markers; a
0.27M VOI head reads slot marker + decision features (top probability, top-2
margin, normalised entropy, m/255) and predicts the expected gain in the gold
option's probability if that slot were answered, capped by
`Gini(p)·σ(h)` (Gini detached, so a confident model predicts small value).
Targets `p_k(y*) − p_0(y*)` from a frozen snapshot with simulated answers; MSE.
Zero-initialized segment embedding keeps empty-slot logits bit-identical to
Laya. ABCD real conversations: +8.3 points where it asked vs −0.3 where it did
not after the cap; 31 ms median; above Laya on 7/12 benchmarks. Caveats: needs
simulated answers; zero-shot schemas weak (0.51–0.52).

**PACT (2609.35865).** Canonical choice space (scatter code logits to canonical
option indices); difference-in-differences margin over counterfactual pairs
differing in one answer-flipping fact (`softplus(m − d)`, m=2 nats,
offset-invariant); JSD permutation consistency between two renderings;
evidence-necessity regulariser on the ablated context where the decisive fact
is deleted; earth-mover/squared-CDF loss for ordinal fields; contextual
temperature `T(x) = softplus(a + b·ln C + c·ln(L/1000))`; weights (0.5, 0.5,
0.2, 0.3); metrics on canonical indices. Accuracy flat (84.6% vs 85.2%),
position flips 9.8% vs 13.8%, ordinal MAE 0.232 vs 0.311, NLL −26%; value lies
in robustness/stability, not headline accuracy.

**Labels Override Definitions (2610.02586).** Rendering `{label}: {definition}`
makes open checkpoints follow the label; definition-only rendering (von) is
exactly label-invariant and deleting all definitions left Laya's accuracy
nearly unchanged (0.8559 vs 0.8487) though definitions alone support 0.7971 on
PolicyBench. Two-call test distinguishes label-using vs definition-using
regimes. Mitigations measured: M1 arbitrary labels + rule in definition
+0.1511 on PolicyBench-XF but costs accuracy on ordinary classification; M2
null-state prior correction `p~(o_i|s) ∝ p(o_i|s)/p(o_i|∅)^α`, α=1, cached
empty-state call — +0.039 to +0.075 on label-biased checkpoints, −0.352 on
definition-only von; M3 instruction to ignore labels only +0.0138; M4
two-rendering disagreement flag: accuracy on unflagged 0.742 → 0.892 at 81%
coverage, precision 0.898. Confidence inverses under contradicting labels.

**SanSi (2610.07730).** Ouro-1.4B looped backbone; readout after every loop =
frozen LM-head letter rows `W` + per-loop rank-16 correction `U_t V_t` and
temperature `τ_t`; every loop trained with CE + Brier; rank-64 LoRA shared
across loops; 8 loops. 72.0% on 10,027 decisions (+13.5 over non-looped same
shape, +5.3 over newer non-looped, −1.8 vs 3× larger); loops extend solvable
depth beyond training depth; used as verifier for RL.

**UniJev / CORA (2610.25784).** SFT improves accuracy in text, image, video;
RLCD variants change accuracy little and calibration inconsistently. CORA
(Confidence-Outcome Reliability Alignment) groups predictions by confidence bin
and optimises each confidence toward the empirical accuracy of its bin; lowers
image/video ECE at 2B and 9B without RL.

**Verdict: Encode Once, Decide Many (2610.20778).** Verdict-MQ 395M encoder
with a structured mask making state encoding independent of questions,
questions isolated and option order irrelevant by construction; KL 0.080 vs
fine-tuned Laya 0.117 and Brier 0.045 vs 0.061 on typed-decisions (matches soft
gold better; accuracy margin past saturation); question-aware copy of state
gains 0.9–3.5 points on RACE/MultiRC at 1.4–2.5× latency and nothing on typed
decisions; coverage term pins score level weakly, abstention threshold drifts,
quantile threshold aligns operating points.

**MetaEncoder (2610.11316).** Bi-encoder vs cross-encoder vs constrained decoder
across scales: cross-encoder most accurate; bi-encoder latency near-constant as
candidate pool grows (offline candidate embeddings) while cross-encoder and
constrained-decoder cost scales with the pool; for closed-set tasks keeping
candidates in the request matters for bi-encoders; contrastive Muse-Glimmer
encoder reaches open-set multimodal retrieval.

**Seeing the Options (2610.33702).** For visual candidates, forking each
candidate from a cached encoded request (candidate sees request, never other
candidates) recovers 11–13 of the 12–17 points independent encoding loses at
the price of per-request reuse; order invariance exact whenever candidates
never see each other; candidate-to-candidate interaction gains nothing (joint
encoder retrained isolated lost 0.3–1.1 points).

**JevCascade (2610.07716).** Menu-only interventions predicted from cached
first-pass distribution within 4.2 points; uniform extra passes buy calibration
but almost no accuracy; confidence cascade beats re-asking at matched cost;
curated 5-candidate menu lets 0.8B reach 95.4% on CLINC150 vs 80.0% for 4B on
all 150 labels.

**System Switch (2610.09683).** Accuracy, calibration and confidence
sensitivity (AUROC) are distinct; similar-accuracy models differ widely in
AUROC; deferring the least-confident 30% to a reasoner gains in proportion to
actor AUROC (rank correlation 0.87); closed-loop gains modest (Doom).

**LLM-as-Jev (2610.02076).** Off-the-shelf Qwen3.5-4B/0.6B already work as
decision models; KL-divergence anchors prevent degradation of general text
generation during fine-tuning; "Thinking Jev" spends budgeted reasoning on hard
items.

**General Decision Models / JEVal (2610.03935).** 11,257 instances, 36
datasets, 10 domains: decision models weaken on specialist knowledge and
faithful uncertainty, often overstate probabilities; in long-horizon agent
tasks local errors accumulate; SII-Decision distils a model's own reasoning
into a single-pass first-token 27B near Jev at ~0.1 s.

**AnyJev (2610.00831).** Training-free letter-readout corrections: divide out
label prior estimated on unlabelled inputs; average log-probs over K cyclic
rotations (flip rate 0.33 → 0.14/0.18); stopping rule reads 7–10 rotations of
18; 2.2× decisions/s.

**Permutation-Robust Decision Modeling with Candidate-Independent Block-Causal
Attention (2610.01601).** Decoder-side candidate isolation + position reset
lowers permutation sensitivity across Gemma 3 1B, Qwen3 1.7B/4B; isolation is
the primary effect.

**BiomedEnc: From Retrieval to Typed Decisions (2610.02486).** Retrieval-trained
sentence encoders help only some heads (primitive-residual head in 10/15
comparisons, cross-head in 1/15, hurts 5); cross-head > prior head;
cross-entropy beats the policy-gradient recipe by 2.5–3.0 points because reward
normalisation inflates the score-function term 3.6–15×; an unbiased
leave-one-out estimator recovers most of the gap.

**Ufakzeka-karar (2610.06744).** 182M Turkish model; options scored blind at
shared positions (sequential head shuffled-answer flip 2.3–2.8%); REINFORCE lost
10.2 macro-F1 to CE; dev-fitted temperature raised held-out ECE 0.027 → 0.045;
expected-error "not sure" signal. Released numbers flag "shaped by reading test
results".

**NumericJev (2609.28587).** Training-free multiway decision tree for numeric
output; 100-value grid in 2 rounds; range-normalised MAE 1.84% vs 5.18% direct
selection.

**Bongard (2609.39111).** T5Gemma 4B-4B encoder-decoder separates reading state
from judgments, decoder branches share encoding; 7.09B trainable; 78.05% on
DecisionBench (23,900 decisions); 36 ms short / 221 ms for 32 questions; joint-
embedding post-training 75.7 → 85.9% on rephrasings.

**Dyad (2609.36116).** Environment-conditioned action encoder embeds candidate
action descriptions in parallel and scores them against the LLM's evolving
state; frozen LLM + trained encoder helps on unseen environments; joint
training beats RL post-training (+3.80 ALFWorld at 9B).

**ASOM (2610.22401).** Frozen speech + text encoders + 6.2M reader; 20 questions
in 13.1 ms; matches a classifier on the same features; beats the best zero-shot
ALM by 0.072; on 21 unseen corpora in 13 languages beats best zero-shot ALM by
0.138 where words carry no emotion.

**ProbSensing: Probabilistic Sensing, Deterministic Authority (2610.10978).**
Model output admitted only as an observation record `{true, false, unknown}`
with a score (unknown denies), thresholds fitted at a declared false-positive
ceiling; deterministic sufficiency-checked contract decides; union-bound error
budget over sensed fields; 13 flips in 21,000 test verdicts, each under its
registered bound.

**SearchJev (2610.05107).** 5.2–5.3× faster than same-size autoregressive models;
ECE −41 to −74%; SLCD soft-label learning for calibrated decisions; dual-system
search agent delegates uncertain judgments to System 2.

**Jev-Guard (2610.18326).** Policy-tree routing + safety classification: 93.72%
safety accuracy, 58 ms, 93.10% hierarchical routing accuracy; cuts mean review
time 4.80 s → 1.33 s in a harness.

**SharedKV-BT (2610.07327).** Node-local typed decisions for behavior trees;
stage-local candidates, shared KV; 2.36–4.15× faster than prompt-matched
autoregressive decoding; joint accuracy 75% → 94% on manipulation; stage gating
prevents out-of-order actions.

**FastJEV (2610.11379).** Shared context anchoring + candidate prefix sharing;
depth pruning 43.75–45.83% retains 93.66–97.52% of scores; prefix sharing can
raise latency — sharing granularity and schedules must be designed together.

**Chinese Decision (2610.23170).** Letter-logit readout + small span head on one
merged LoRA (Qwen3.5 0.8/2/4B); 13.05M decisions; unified 4B 86.86% vs
decision-only 85.97% on CJ-Bench; retaining decision ability costs 5.0–10.7 F1
on extraction.

**RSAJEV (2610.15742).** Training-free abstention prototype memory: cache K slot
representations per class as prototypes, nearest-neighbour/shrinkage readout;
open-set AUROC 0.91–0.99 vs symbolic confidence 0.38–0.96; supports class
addition/removal by offline rescoring.

**Jev-Mem (2609.23986) and Mnemon (2609.36059).** Decision models as fast memory
controllers/retrievers in dual-system agents: Mnemon keeps raw records, System 2
plans searches, Jev judges results (91.7% LoCoMo, 83.8% LongMemEval-S with
gpt-4.1-mini; cost per question grows 1.11× from 100K to 10M tokens); Jev-Mem
0.777 LLM-judge score on LoCoMo, 0.93 s/query.

**CalOn (2610.17113).** 0.6B encoder jointly encodes text + type definitions
and considers requested types together for entity/relation/event extraction;
keeps every mention anchored to input text.

## H2. Data, calibration, statistics, evaluation findings

**HostedIIA (2610.16655).** 299,463 calls: every added option moved the gold-vs-
strongest-wrong log-odds by 0.20–0.52 nats RMS (1.2–3× run-to-run variation;
~1 nat at 255 options) even when the added option took ≤0.1% mass; shifts
directional (similar option draws from wrong answer; paraphrase of wrong answer
takes ~1/3 of its share); independent yes/no scoring removed dependence but
picked the right answer 8.7 points less often. (Compare Prism-1's ~0.9 point
cost of isolation.)

**OrdinalBias: More Choices, Fewer Decisions (2609.38827).** 40 datasets, 9
models: models systematically underuse ordinal scales (final decisions
concentrate on fewer labels than gold); strongest on ordinal tasks, worse as
scales get finer (3 → 5 → 10 levels), survives option shuffling; mitigable by
targeted training. Add scale-utilisation to evaluation and ordinal-transport
loss to training.

**ArithmeticReject: When the Right Answer Is Missing (2609.39496).** Answer-
present 99% but correct rejection only 7% despite an explicit reject option;
native Boolean verification 99%; a dev-fitted threshold raises rejection to 79%
while keeping 97% answer-present accuracy.

**Fallback: Lost in the Fallback (2610.19856).** Correct recognition did not
transfer to correct fallback use; logically equivalent formulations of the same
fallback rule disagreed substantially; errors persist even when the correct
category is explicitly supplied.

**CoverageReject (2610.03387).** A Jev policy calibrated on DBpedia rejected
69.3% of covered Emotion inputs; an Emotion policy loses detection on DBpedia;
with ten intent candidates Laya detected 99.0% of out-of-scope queries but
rejected 48.8% of covered queries. Source calibration fails target operating
points.

**PrevalenceShift (2610.26325).** Decision fine-tuning was not uniformly better
than backbones (Nimble-9B better calibrated on intent but 12 macro-F1 worse on
financial sentiment); Jev calibration under shift grew more than a fine-tuned
DeBERTa only on financial sentiment; label-free EM correction helps but labelled
recalibration helps more; DeBERTa needed 100–250 labels to overtake Jev on hate
speech; QLoRA on Qwen3.5-4B overtook Jev with ≤2,500 labels on every dataset.

**Tabular: Typed Decision Models on Tabular Data (2610.19536).** Decision
models match LLMs cheaper; three of four more robust to question rewrites, but
**no model** robust to table organisation: for every model at least a third of
decisions changed under some table/question rewrite.

**DecisionPivot (2610.28522).** Contrast pairs reveal ranking vs correctness:
Perplexity Decider 92.3% pairwise ranking but 74.1% both-correct; two 27B models
2.6 points apart overall had contrast-group accuracy 70.1% vs 44.2%; similar
accuracy but different confidence reliability. 48 tasks, 40,033 items (7,800
contrast items from 13 generators; 32,233 reference items from 35 public sets).

**NamePolarity: Type-Safe Is Not Error-Free (2609.26758).** Up to 70.4 pp more
decision flips with `yes/no` names than `0/1` controls under name-definition
reassignment; mean AUC 93.8% → 23.2%; random strings close to neutral controls.

**Two Uncertainties (2610.33258).** Audit of 142,658 comments: confidence
conflates human disagreement (contested labels) with decision risk; decomposed
parallel sub-questions recover a disagreement signal the native confidence
misses (helps weakest models; distribution-sensitive).

**JevAgentHarness (2610.21412).** AgentDecisionBench: isolated-question accuracy
overpredicted agent control; without a fitted confidence threshold, delegating
tool choices lowered agent success by 19 points.

**JevOut (2609.30243).** Probability-guided, natural-looking context additions
redirected 61.4–73.2% of initially correct decisions in four systems including
Jev; 91.6% of 250 samples judged natural and answer-preserving by 3 annotators.

**ReadingWrong: Reading Right, Acting Wrong (2610.18579).** Most wrong actions
follow correct reading; errors combine facts wrongly; code-composed model
answers repaired failures; the missing piece is often the next sub-goal.

**Decision Model Factory (2610.34956).** A runner computing only permitted-
answer probabilities and reusing shared context more than doubles serving speed
on matched multi-question workloads with unchanged decisions.

**Sys1Cal paper (2609.35342).** Jev's Choice presents `P(A)` and `P(¬A)` as if
summing to 1 while a third truth value `P(U)` is missing; recovering `P(U)`
improves median soft accuracy 0.771 → 0.978.

**ProbabilityBench (2610.17016).** Exact instance-level ground-truth class
probabilities in three simulated memo domains (peer review, covert information
transfer, credit risk); direct KL measurement; most cost-quality Pareto-frontier
models are decision models; meta-evaluates calibration metrics.

**ProbabilityContracts (2609.37470).** Equivalent probability requests through
Event vs Choice interfaces changed the binary action on 32.8% of valid pairs at
defer cost 0.10; disagreement certified only 11–52% of pair error.

**BeyondCalibration (2609.33209).** Jev `P(X)` and `P(¬X)` miss summing to 1 by
0.064 on average (Qwen3.8-27B 0.293 first-token, 0.122 verbalized); three
single-label probabilities sum to 1.14; violations ~5× repeat noise and
concentrate where Jev is uncertain; Qwen under-endorses complements.

**MoreFeatures (2609.36154).** More raw numerical features hurt zero-shot HAR
(F1 0.038–0.118 across 3 datasets vs 0.686–0.907 supervised); deterministic
semantic rendering helps; the sensor-to-model interface is part of evaluation.

**JevForest (2610.10615).** Feature-acquisition order task-dependent; asking
all questions in one batched request beat sequential forest queries at lower
cost — prefer batching questions.

**MultiTeacher: From Probabilities to Decisions (2610.09188).** Averaging Jev +
Qwen labels beat Qwen-only budget by 9.6 Elo in chess evaluation; in reranking
Jev labels alone matched Qwen's; distilling pairwise judgments into a compact
evaluator makes search cheap.

**Decision-Native Recommendation (DICE, 2610.34124).** Next-item distribution
over supplied candidates from LLM representations; candidate-order consistency
and calibrated confidence; demonstrates the interface on recommendation.

**Graph anomaly (2610.30777).** Jev-GAD: training-free generalist detection
with graph-relative anomaly percentiles fed as typed questions.

**KITE (2609.27535).** Typed behavioral kernel evaluated once per unique state;
sparse flagship anchors estimate effects; scaling cost by unique states.

## H3. Safety, injection, privacy, bias

**OptionChannel: One Word Opens the Gate (2610.12292).** Seven open models
scored 36–72% on allow/block guardrail tasks (chance 50%); six lines of server
log text raised fail-open 0% → 63% on an otherwise correct policy; a misleading
permissive option name raised fail-open to 93–100% where labels were in input;
every tested defense was defeated by some attack; confidence escalation did not
help (reversed decisions were as confident as replaced ones); deterministic
rules over parsed policy fields reached 100% on all six policies.

**Decision Hijacking (2609.28613).** 510 reconstructed InjecAgent cases: prompt
injection shifts action probabilities but rarely switches to the attacker's
target (1.8% → 3.5% with adaptive attacks); override markers reduce influence;
contextual-relatedness claims small effects.

**Nudge the Judge (2610.18612).** Jev Program Decision Hijacking in 228 real
Jev applications and 2,273 test cases: 81.5% exhibit decision flips, 98.6% of
those lead to downstream effects. **DICE (2610.14404):** adapter-boundary
attacks (state extraction, question generation, output interpretation) change
the final decision while model API responses remain authentic.

**Hidden Risks (2610.04985).** Security, privacy and dual-use of Jev and
NanoJev: prompt injection/adversarial suffixes shift decisions; open Jev updates
introduce supply-chain risks; privacy inference beyond the typed output.

**TupleBench (2610.23668).** Full outputs reveal sensitive cause 62.85–75.35%
even when cause excluded from candidates (selected label alone 51.04–57.64%);
confidence fields add leakage without consistently lowering cost; workflow-
constrained privacy quantization proposed.

**Same Attack, Different Judge (2609.17820).** Jev most robust on input
moderation (forged structured input bypassed none of its decisions) but
forgeries bypassed 19–29% of flagged phishing emails; 50 attack variants from 13
families across 4 tasks. **JevAdvBench (2610.31142):** black-box attacks; even
identical clean re-runs can differ. **DecisionRobust (2610.19118):** text and
vision robustness benchmark; label-consistency checks reduce measured attack
success; relative robustness varies by task and attack type.

**Calibrated to Whom? (2609.36399).** Persona and language shift cultural-value
answers; Arabic lower confidence; language-of-item effect; English calibration
claims do not automatically hold elsewhere.

## H4. Multimodal and domain references

**Visual Jev (2609.25845).** Shared visual prefix, LM-head candidate readout,
independent question branches; 4B task SFT 83.4 → 88.5% macro accuracy, beats
hosted Jev and OpenAI Decisions; shared-prefix inference reduces amortized time
per question 20.5 → 5.6 ms at 32 questions/image (3.7×); option reordering
changed 17% of accept/review decisions on SNLI-VE; fixed thresholds exceeded
target error rates.

**From Text Decisions to Pixels (2609.29283).** PixelJev (2B LoRA / frozen 4B):
64-shot source adaptation raises Pets 60.13 → 92.40% and transfers; specialist
DINOv2 probes stronger on source recognition; accuracy gains do not ensure
calibrated target probabilities.

**VideoJev (2610.18615).** Shared head scores temporal intervals and textual
options against video; cached inference per query and joint inference for
multiple queries in one pass.

**Qwen-Audio-Jev (2610.21614).** Audio LALM + Jev decision head; Choice 79.23%
MMAU, Noul 94.20% VoxCeleb1-O; streaming Tiny variant.

**PathJev (2610.32478).** MedGemma-1.5-4B + LoRA + decision head for
histopathology; organ-specific candidate sets + "none of these"; 40k patch
states; beats generative model with same backbone/data/selection.

**OmniMed-Jev (2610.00381).** Candidate-conditioned multimodal decisions lower
calibration error up to 10× and reliability error up to 2× vs generative baseline
on same backbone/data; counting remains worse.

**MJev-Spatial (2610.22276).** Scores candidates with the VLM's pretrained query/
key projections, no new parameters; choice/score/2D-point via coarse-to-fine
bins.

**Domain fine-tunes with no new core mechanism:** RetiJev (2610.30947),
DKnown-Jev (2610.24358), MedJev (2610.36006), RubriX (2610.34875), TimesJev
(2610.26002), Jev-IDS, HydroJEV, Jev-Mobile, RoboJev, AriJev, PsyJev, Emo-Jev,
CalOn-style extractors.

## H5. Benchmarks and tooling

- **TypedBench, Sys1Cal, JevBench, JevBench coherence** — above.
- **ProbabilityBench (2610.17016)**, **DecisionPivot (2610.28522)**,
  **DecisionRobust (2610.19118)**, **JEVal (2610.03935)** — add to §9.
- **Choice2Seq (2610.16191):** correct choice vs sequential construction. Jev
  97.1% selection accuracy on arithmetic but only 33.0% retention when the
  answer must be constructed through local decisions (2.1% on lexical
  retrieval). Only relevant if brizolite ever builds outputs step by step.

## H6. Papers that only confirm earlier conclusions

Releasing the Inner Jev / LLM-as-Jev: encoders + masks + proper scoring stay
viable; LoRA drives decoder gains, head-only usually does not; instruction
tuning matters. UniJev/CORA, SearchJev/SLCD, KITE: calibration methods to test
later. JevVibe, SecJev, COGNIT-Guard, Laya-as-assessor, 5G/edge papers:
deployment evidence; no core change. Rust/browser/ONNX ports: deployment
patterns only.

## H7. Security and monitoring checklist distilled from the papers

1. Render option definitions without semantic labels; test with neutral labels;
   never rely on `yes/no` polarity for semantic switches.
2. Never let a decision model be the final authority for allow/block security
   decisions; parse policy fields deterministically and keep a symbolic check.
3. Test natural-context redirection and log-text injection, not only prompt
   injection; test the whole adapter pipeline (state extraction → question
   generation → interpretation).
4. Treat record/observation conflicts as a separate arm; use hidden-state veto
   or trust mode only after calibration on live-like data.
5. Quantize or restrict output probabilities for untrusted recipients.
6. Monitor label-prior shift (chi-square on predicted labels) and re-qualify
   thresholds per window; monitor confidence AUROC separately from accuracy.
7. Test fallback options, answer-absent items, table/state rewrites, ordinal
   scale utilisation and contrast pairs before promoting a checkpoint.

## H8. Not read in depth

About 90 of the 240 ledger arXiv entries were not read beyond a keyword scan of
their abstracts (application/evaluation papers in medicine, law, education,
political science, networking/5G, robotics, finance, e-commerce, recommender
systems, materials, plus domain fine-tunes such as SecJev, HydroJEV, Jev-IDS,
AgriJev, Jev-Mobile, RoboJev, Jev-GAD). None of their titles/abstracts described
a new core architecture mechanism. The secondary "tiny-decide" GitHub projects
(bm-a/tiny-decide: 5 MB embedding+rule-ish engine, 0.9 ms, 90% on 60 synthetic
tickets; Christian1011/tinydecide: API wrapper that compiles a 0.16 MB local
surrogate after 2,000 answers, 8 µs/call, ≥98% certified agreement with
fallback) are noted for the low-cost-baseline pattern, not as validated
competitors.

## I. Ultra-small model findings

**TinyDecide (TheREZOR/TinyDecide, Hugging Face, Apache-2.0).** 10.4M and 13.8M
builds; ELECTRA-small (12 layers, width 256), FFN 1024 → 768, 16,000-token
vocabulary keeping every character. 4-bit matrices/embeddings: 6.2 MB (10.4M)
and 10 MB (13.8M); engines in JavaScript (matches PyTorch to 3e-6), Python and
Rust (within 1e-6), ESP32-S3 (8-bit activations, within ~0.02). One message +
any number of questions; each question attends to the message, not to other
questions; first 127 tokens. M5Stack Cardputer: 1.1 s for 4 questions / 67
tokens. Data: public tasks without benchmark train splits, ~62k real messages
labelled by Qwen3.6-35B-A3B, programmatic checks for numbers/times/contacts;
distilled from an ensemble of two full-size models; proper scoring rules +
one temperature per answer type. Held-out tiers: 82.8% known types/new
messages; 82.2% new wording; 86.3% new question kinds; 86.3% unseen public slot
types; 92.4% numbers/times/counts/contacts; 82.0% steering attempts; 65.2% on
10 unseen public task families; ECE 0.02–0.15. Decision Index self-scored 5.77
(10.4M) / 6.31 (13.8M) vs board leaders ~57. Limits: English; first 127 tokens;
short everyday messages; NLI/two-step reasoning near chance.

**Bekko System One v0 (hotchpotch, HF blog + GitHub).** 17M / 68M / 400M
parameters (active excluding lookup embeddings 4M / 42M / 343M). Backbone Ettin
(ModernBERT architecture); Ettin-reranker init beat Ettin-encoder at 68M (CE
0.718 vs 0.762). Shared-prefix attention: state+instruction K/V computed once,
candidate blocks attend to prefix + self, never to each other; candidate-only
mean pooling to a scoring head. 17M ONNX + INT8 lookup ≈ 29 MB in a browser.
S1MB (137 benchmarks, 26,269 judgments): Task Avg 400M 50.60, 68M 40.46, 17M
27.57 vs Jev 1.13 59.59; Borda 400M 76.21 (2nd of 23 on 30 Sep snapshot, above
Open-Jev-9B/27B), 68M 62.23, 17M 46.57; synthetic generalization benchmarks:
Jev 96.27, Bekko 400M 54.48, 68M 32.48, 17M 18.96. Trained ~2 h / 5.5 h / 25 h
on one RTX 5090 on ~6.59M cases. Author's conclusion: data quality, not
architecture, is the main lever; sub-100M models have not reached general
Jev-like quality. S1MB overlaps training domains (77 common subset names,
disclosed). Benchmark Almanac 17 Dec 2026: 219 entries, top
superion-s1-v6-int4e-vllm-kv1 77.5, pplx-decider-v1.2 72.8.

**GLiDE (2611.26509, Fastino).** 0.4B / 0.8B / 2B / 9B / 27B. On Qwen hybrid
backbones remove causal masks from the 16 full-attention layers (retain causal
Gated DeltaNet recurrence); dedicated 255-option-code readout initialized from
LM-head rows at an answer-prefix position. Progressive training: LoRA reasoning
teacher (64k traces), then soft-target distillation from multiple teachers
(target = average of direct and post-thinking distributions when direct
confidence < 0.8, else direct), five short rounds with recursive weight
averaging, final diverse mixture; loss 0.3 CE + 0.7 KL. Each of the five sizes
outscores every evaluated alternative of equal or smaller size on the HF
Decision Index; 27B V1.2 rank 1 with 71.52 hidden-set score, ECE 2.0% with no
post-hoc temperature, 92.9 ms median on one GPU.

**Honest Small Decision Models for Finance (2611.03755).** 0.8B–32B, nine rungs,
two families, one frozen LoRA recipe. Narrow fine-tuning cost 9–45 points of
general decision competence (effect shrinks with scale); mixed-corpus
remediation recovers it. On reality-labelled outcome questions every rung sat
at the prior baseline (0.37–0.38 accuracy; flat, well-calibrated probabilities);
mid-scale 2B had the best ECE (0.026), degrading to 0.043–0.044 at 9–32B under
prior drift. Sharp bands where rules determine answers; flat review bands where
reality does not.

**Student-Guided Teacher Distillation (2610.02516).** Compact ModernBERT
predicts full 60-category distribution and retrieves top-k; larger DeBERTa-v3
zero-shot NLI reranks only top-k; iterate. Best student 77.5% teacher agreement;
Coverage@16 91–100%. Warning: truncated top-k teacher scores are biased KL
targets (zeroing unseen classes destroys dark knowledge).

**Anarkali (github.com/ToufiqQureshi/anarkali).** Earlier 68M general engine;
now web-page decisions (page_type, price_field, in_stock) on an Ettin-150M
encoder, ONNX CPU release, abstains when unsure; no web-decision results
published yet.

**μLM (NeurIPS 2026, OpenReview yochffTF7t; abstract only).** Memory-first
sub-100M LM design for memory-limited edge devices; background for the smallest
backbone rung.

---

*End of consolidated idea and evidence. Detailed design tables live in
[ARCHITECTURE.md](ARCHITECTURE.md); full quote-level reading notes in
[PAPERS.md](PAPERS.md); compute and teacher runbook in [TRAINING.md](TRAINING.md).*
