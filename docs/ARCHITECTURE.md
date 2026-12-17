# Brizolite Architecture — Draft v0.1

Status: design draft, 17 Dec 2026. Nothing here has been trained or measured yet.
Numbers tagged with a paper are copied from that paper and are expectations, not
Brizolite results. **MUST** marks load-bearing decisions; **SHOULD/MAY** marks
defaults to validate. Paper-by-paper notes are in [PAPERS.md](PAPERS.md).

## 0. Summary

Brizolite is a **decision-native encoder**. One bidirectional backbone reads a
request serialized as a prefix tree of blocks (state, questions, options) under a
block attention mask with logical positions. It returns a calibrated probability
distribution for every question plus a coverage (abstain) signal, in one forward
pass, without generating text.

The core, **Brizolite-E**, combines the parts that papers currently keep separate:

| Concern | Mechanism | Source |
|---|---|---|
| Question isolation, option isolation | Prefix-tree blocks + block attention mask + logical positions | [NDM] |
| Option-order invariance | Options share logical positions and never attend to each other | [Prism-1], [NDM] |
| Comparison inside a question | Small permutation-equivariant set head after the encoder | [NDM] |
| Exact numbers, dates, money, rules | Deterministic value features + rule-engine facts + 3-step recursive core | [Beveridge] |
| Null / abstain | Coverage head over max option score; joint loss with the decision | [Jeva] |
| Calibration | Post-hoc temperatures per (primitive x option-count bucket) | [Laya/Vega], [Recalibrate] |
| Risk guarantees | Split conformal prediction sets, Learn-Then-Test thresholds | [Laya/Vega], [RiskBudget] |
| Cache | State KV cache; optional option-memory bank mode | [NDM 4.6], [Jeva] |
| Untrusted evidence | Optional authority-isolated "trust mode" | [TrustJev] |

## 1. Contract and requirements

### 1.1 Interface

Request:

```json
{
  "state": "Customer was charged twice for invoice #4411 and threatens to cancel.",
  "questions": {
    "queue": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "Invoices, payments, refunds",
        "technical": "Bugs and outages",
        "other": "Anything else"
      }
    },
    "urgent": {
      "type": "noul",
      "instructions": "Does this need urgent human attention?",
      "criteria": {"true": "Needs attention today", "false": "Can wait"}
    },
    "severity": {
      "type": "score",
      "instructions": "How severe is this issue?",
      "criteria": ["low", "medium", "high"]
    }
  }
}
```

Response (one entry per question, no text):

```json
{
  "answers": {
    "queue": {"type": "choice", "choice": "billing",
              "probabilities": {"billing": 0.91, "technical": 0.06, "other": 0.03},
              "coverage": 0.98, "abstain": false,
              "prediction_set": ["billing"]},
    "urgent": {"type": "noul", "noul": 0.42, "abstain": false},
    "severity": {"type": "score", "score": 1.4,
                 "probabilities": {"low": 0.08, "medium": 0.44, "high": 0.48},
                 "abstain": false}
  }
}
```

`choice`, `score` (expected level), `noul` (probability of `true`), `confidence`
are derived from the distribution in code, never generated. `coverage`,
`abstain`, and `prediction_set` are described in section 3.

### 1.2 Requirements

- **R1 Single pass.** All questions are answered in one forward pass. No output
  tokens, no autoregressive loop, no JSON parsing of model text.
- **R2 Question isolation.** The answer to a question does not depend on which
  other questions are in the request. Dependencies are made explicit in code
  (answer composed into a later state, or combined by a rubric).
- **R3 Order invariance by construction.** Reordering options cannot change any
  answer or probability.
- **R4 Option-set semantics.** The default `set_head` lets options of one
  question interact after isolated encoding: permutation-equivariant, but **not**
  independent of irrelevant alternatives (IIA). `strict_luce` mode removes that
  interaction: scores depend only on state, question and one option, satisfying
  Luce's choice axiom (an added option renormalizes the others, never reverses
  them). Pick per workload; report which one a checkpoint uses.
- **R5 Null is first class.** "No option fits" is estimated by a coverage head
  that does not depend on how many sibling options exist.
- **R6 Exact numbers where numbers decide.** A deterministic front-end supplies
  typed value features and exact facts from a rule engine.
- **R7 Cacheable.** State representations can be reused across slices and
  follow-up requests; an optional bank mode makes option representations reusable
  across requests.
- **R8 Authority separation where evidence is untrusted.** Optional trust mode
  bounds how much untrusted evidence can move a policy-driven decision.

Non-goals for v0.1: chat or free text; multi-step reasoning; generating the
option list itself (that is a separate candidate formalizer); selecting among
several simultaneously correct options via thresholds; images and audio. Those
have known homes (section 5) but are not core.

## 2. Core architecture (Brizolite-E)

### 2.1 Backbone

- Bidirectional ModernBERT-family encoder (RoPE, alternating global and local
  attention): ModernBERT-base for smoke tests, ModernBERT-large for the main
  English model, mmBERT-base for multilingual. [NDM][Laya/Vega][Beveridge]
- **Freeze the token embedding table.** Train the transformer body, the marker
  offsets and the new heads. NDM's instance trains 110M body parameters and adds
  6.4M new parameters against a frozen 197M embedding table. [NDM]
- Rationale: bidirectional reading inside an option block is what the task needs;
  an encoder costs several times less per token to train and run than a decoder
  of comparable quality; references measure 4.9 ms (H200) / 60 ms (Apple M4 Pro
  CPU) for a ModernBERT-large decision model and ~33 ms (T4) for Laya.
  [NDM][Beveridge][Laya/Vega]
- Decoder track (Qwen-class + LoRA + pointer head, looped variants) is optional
  and lives in section 5.6; it does not change the contract.

### 2.2 Request serialization: a prefix tree of blocks

A request is a tree of token blocks:

```
[STATE] state text
  [Q:choice] instruction + criteria descriptions
     [OPT] label: description        (one block per option, siblings)
     [OPT] label: description
  [Q:noul] instruction + true/false criteria
     [OPT] true: criterion
     [OPT] false: criterion
  [Q:score] instruction
     [LVL] 0: low description        (ordered levels, siblings)
     [LVL] 1: medium description
```

Rules:

- **Every primitive is a distribution over explicit options.** Noul becomes a
  two-option question (`false`, `true`; positive option = `true`). Choice options
  render as `label: description`. Score levels carry their numeric value and
  description and stay ordered. This unifies scoring, coverage and calibration.
  [Beveridge][Laya/Vega]
- **Markers are reserved vocabulary entries** (`<state>`, `<q:choice>`,
  `<q:score>`, `<q:noul>`, `<opt>`, `<level>`) with trainable embedding offsets,
  initialized to the mean embedding of an equivalent short phrase
  ("Option:", "Level:"). The embedding table itself stays frozen. [NDM]
- **User text cannot forge markers.** Escape or strip literal marker spellings
  in all supplied text before tokenization. [Laya/Vega][TrustJev]
- **Physical layout puts questions and options before the state block.** The
  encoder is bidirectional, so physical order carries no semantics; only the
  logical positions and the mask do. Putting questions first guarantees they are
  never the part that gets truncated when the state is long. [Beveridge]
- **Logical positions follow the tree, not the sequence.** The state block owns
  positions `0..S-1`. Every question starts at position `S`. Every option of a
  question starts at the question's end position. Siblings therefore share the
  same logical positions; local attention windows are measured on logical
  positions. [NDM]
- **Overflow.** If a request does not fit: (a) large option sets are sliced
  across sequences, each slice repeating the state and one question; outputs per
  option are independent, so slices merge to the same answers as the full tree
  [NDM Prop. 3]; (b) a state longer than the remaining budget is cut at the
  limit and the response reports `truncated: true`; chunked evidence attention or
  retrieval is future work (section 5.1).

### 2.3 Attention mask

For token `t` in block `b(t)`, with `anc(b)` the ancestor blocks of `b`:

```
M[t, u] = 0      if block(u) in { block(t) } U anc(block(t))
         -inf    otherwise
```

Applied at every layer; local windows are logical-position windows.

What holds by construction in exact arithmetic:

1. **Option permutation.** Permuting options permutes their outputs and changes
   nothing else (siblings share positions and never attend to each other).
   No order-consistency loss or order augmentation is needed. [NDM][Prism-1]
2. **Question isolation.** A question's output is identical whether or not other
   questions are in the request. [NDM]
3. **Slicing.** Splitting a question's options over several sequences or
   evaluating root-to-leaf paths separately gives the same outputs. [NDM]
4. The state block attends only to itself; each option block sees its own tokens,
   its question block and the state; a question block sees itself and the state.

Also: `strict_luce` mode is this same tree with the set head disabled and the
option scorer depending only on `(question vector, option vector)`. [Prism-1]

### 2.4 Numeric front-end (`facts` module)

Handles questions whose answer depends on arithmetic, dates, money, counts or
thresholds. Deterministic code, not learned. [Beveridge]

- **Typed value features.** A parser finds money amounts, dates, times and plain
  numbers in state, instructions and options. Each occurrence yields 22 features
  (one-hot kind, signed log magnitude, date ordinal, 16 Fourier features of log
  magnitude), projected to model width by a **zero-initialized** linear layer
  and added to that token's embedding. The model sees `$9,412.50` both as text
  and as 9412.5.
- **Exact facts.** The same parser feeds a rule engine that computes facts per
  question: comparisons (`cmp`, `pair`), `sum`, `count`, `window`, `run`. Each
  fact has 8 numeric features, a kind, an exact yes/no bit where applicable and
  an exact count. The engine has no learned parameters.
- **Fact vectors.** Combine fact features with the encoder states of the text
  spans the fact refers to.
- **Recursive core.** One transformer layer (width 256, 8 heads) over
  `[question vectors; fact vectors]`, applied three times with shared weights; a
  gated update produces the question state at each step and a halting head gives
  the stop probability. The final per-step distribution is the
  halting-weighted mixture. A direct path lets each question attend to its own
  facts.
- **Exact yes/no path.** For Noul questions that can be settled by a computed
  fact: `P(yes) = a0*sigmoid(b) + sum_j a_j*sigmoid(b + w*(2*beta_j - 1))`, where
  `beta_j` is a fact's exact bit and `a` is a learned selector over "no fact"
  and the question's facts. Initialized so the path starts as the base answer.
- **Numeric operator term.** The option scorer adds a gated term from lexical
  option features and the match between a numeric option and a computed fact
  result (counting questions).

Training loss additions: CE at each of the three recursive steps weighted by
halting probabilities, plus `0.01 * KL(halting || geometric prior)`, plus
`0.5 * selector_loss` pushing the selector toward facts whose bit agrees with the
label. Ablate each piece. [Beveridge]

Start with the module **off** for the language-only baseline and **on** for
numeric/tabular workloads. It costs ~3.5M parameters on top of the encoder.

### 2.5 Vectors, heads and outputs

After the final encoder layer, read one vector per block marker (trainable
offset): `h_S`, `h_Q_i`, `h_O_ij`. (NDM reads one vector per marker; Laya reads
learned `[MASK]` probes placed before each option.) [NDM][Laya/Vega]

Let `q_i` be the question vector and `o_ij` an option vector:

```
q_i  = LN( W_q [h_S ; h_Q_i] + e_type(type_i) )
o_ij = LN( W_o h_O_ij )
```

- **No question-index embedding.** Removing another question must not change
  `q_i`; slot embeddings would leak the request layout. Bound question count by
  token budget, not by learned slots.
- **Set head** (`set_head: on` default for Choice and Score; off for Noul and
  `strict_luce`): two pre-LN transformer encoder layers (width 384, 6 heads, no
  positional encoding), attention restricted to the options of one question plus
  its question vector. Output projections are zero-initialized, so it starts as
  the identity. It is permutation-equivariant: the only place options of one
  question meet. [NDM]
- **Option scorer:** `s_ij = MLP([q_i ; o'_ij ; q_i * o'_ij])`, shared across
  options (`o'_ij` is the set-head output, or `o_ij` when off), plus the numeric
  operator term when `facts` is on. [NDM][Beveridge]
- **Distribution:** `softmax(s_i / T_type)` over options of question `i`
  (`T_type` fitted post hoc, section 3). For Score, levels are also read as an
  ordered scale; `score = sum_k p_ik * value_k`, and the RPS loss applies in
  training.
- **Noul:** `p(true)` is the probability of the positive option.
- **Coverage head** (one per question): learn `b_cov`, `tau_cov > 0`; with
  `s_i` the pre-softmax option scores,

  ```
  rho_i = sigmoid( (max_k s_ik - b_cov) / tau_cov )
  ```

  `rho_i` is the probability that at least one supplied option is acceptable. It
  does not divide by `K`; adding options below the current maximum leaves `rho_i`
  unchanged, unlike a softmax with a "none" option. [Jeva Prop. 2]
  - Closed-set requests (`"open_set": false`, default): `p_i = q_i`, `rho` is
    reported only for diagnostics.
  - Open-set requests: `p_null = 1 - rho_i`, `p_ik = rho_i * q_ik`.
  - Training loss for open-set queries: `BCEWithLogits(g_i, c_y) - sum_k y_k log q_ik`
    where `g_i = logit(rho_i)` and `c_y = sum_k y_k` is 1 when an acceptable
    option exists. All-null examples train only the coverage term (no spurious
    ranking among rejected options). [Jeva, Eq. 9]

Optional secondary head later: per-option **adequacy** (absolute fitness logit
computed before the set head, independent of siblings) for abstention that does
not depend on which rivals were offered. Start with the coverage head. [NDM]

### 2.6 Starter configuration

| Item | Starter value |
|---|---|
| Backbone | ModernBERT-base (smoke) / ModernBERT-large (main) / mmBERT-base (multilingual) |
| Trainable | transformer body, marker offsets, projections, set head, scorer, coverage; frozen token embeddings |
| Readout width | `d_q = 384` (256 for smoke tests) |
| Set head | 2 pre-LN layers, width 384, 6 heads, no positions, zero-init output projection |
| Scorer | 2-layer GELU MLP on `[q; o'; q*o']` |
| Coverage | scalar `b_cov`, `tau_cov` per primitive; shared across questions |
| Facts module | optional, ~3.5M, single 256-wide 8-head layer shared x3 |
| Max input | 4096 tokens starter (ModernBERT supports up to 8192; measure the validated length) |
| Precision | bf16 autocast, fp32 weights and optimizer state |

Measure the validated context length (longest input where accuracy stays within
3 points of the short-input accuracy), as Kev does, and publish it with every
checkpoint.

### 2.7 Training objective and optimisation

```
L = CE(q, y)                         # Choice; soft targets allowed
  + BCE + Brier on p(true)           # Noul
  + CE + lambda_rps * RPS(q, y)      # Score (ordered levels)
  + BCEWithLogits(g, c_y)            # coverage, open-set questions only
  + [facts auxiliaries]              # halting KL 0.01 + selector 0.5
```

- Log-loss is the primary term (strong gradients on confident mistakes); the
  bounded quadratic term (Brier / RPS) keeps a few bad labels from dominating and
  encodes distance along an ordered scale. [NDM][Laya/Vega]
- Soft targets (human label distributions or teacher probabilities) are used
  directly. [InnerJev][Laya/Vega]
- **No reinforcement learning in v0.1.** With labels available, direct proper
  scoring reaches the same optimum as RLCD without sampling variance: REINFORCE
  with reward `r_a = c_a - p_a` has expected gradient equal to minus one half the
  Brier gradient; accuracy-only rewards (0/1) drive overconfidence. RL is for
  cases where only the observed outcome is available. [NDM 8.1][Laya/Vega 5.1]
- Optimizer: AdamW, two parameter groups (body ~2-3e-5, heads ~10x higher),
  5% warmup, linear/cosine decay, gradient clip 1.0, bf16. Batch by token budget.
  Early stop on a fixed validation mix; restore best checkpoint. [NDM][Beveridge]
- Shuffle the order of questions and keep random subsets during training as a
  defensive check that the invariances hold, even though the mask should make
  them hold by construction. [Beveridge]

## 3. Calibration, abstention and guarantees

1. **Temperatures per primitive and per option-count bucket** (`{2}`, `{3-5}`,
   `{6-10}`, `{11+}`; plus a bias for Noul), fitted by NLL on a held-out
   calibration set. Evidence: a single global temperature made Laya's
   bucket-macro ECE worse (0.143 -> 0.173); cross-fitted per-bucket temperatures
   reached 0.073 with ~10 labelled items per bucket. Report pooled and
   bucket-macro ECE separately. [Recalibrate]
2. **Guards.** If the calibration set is separable (all correct), the optimal
   temperature goes to 0; bound it and report it as not identified. Do not allow
   temperature to sharpen predictions unless held-out NLL improves (InnerJev
   restricts T >= 1). [NDM][Recalibrate][InnerJev]
3. **Domain shrinkage.** Fit a domain temperature on real development data and
   shrink it in log space toward the synthetic/reference temperature with a
   weight that falls as the bootstrap uncertainty of the domain estimate grows;
   report both. [NDM]
4. **Prior shift.** Shift the coverage logit (or the abstention option's
   log-odds) by `logit(pi_prod) - logit(pi_cal)` when the deployment rate of
   "no option fits" is known. Monitor predicted-label distributions with a
   chi-square test; SHIFT-Jev detects 95-99% of class-prior shifts that
   confidence-based detectors miss. [NDM][SHIFT-Jev]
5. **Selective thresholds** are fitted on real held-out data: split conformal
   sets per primitive at alpha in {0.1, 0.05} using score `1 - p_y`
   (`{k : p_k >= 1 - q}`), and Learn-Then-Test for a target error or omission
   risk. Evidence: Vega's 90% sets covered 89.0-90.3% on held-out items;
   point-estimate thresholds broke a promised risk bound in 147 of 190
   evaluations while LTT kept it in all; naive thresholds exceeded target risk in
   roughly half of settings versus 7.8% for LTT. [Laya/Vega][RiskBudget][NoPromise]
6. **A single probability is a statement about groups, not a guarantee for this
   item.** Audit per schema, per language/locale, and under typing noise; never
   transfer a calibration claim across schemas. [Recalibrate][NoPromise][Survey]
7. **Abstain decision rule.** Act on the argmax only when the calibrated top
   probability clears the gate and coverage clears its threshold; otherwise
   return `abstain: true` with the distribution. The gate uses the empirical or
   LTT threshold, never raw confidence. [NDM][RiskBudget]

## 4. Data and curriculum

Training data classes (mix all that apply; record provenance per row):

- **Hard public labels** recast to typed questions (classification, NLI, QA,
  intent, moderation). [InnerJev][TypedBench]
- **Human soft labels** where annotator distributions exist (e.g. ChaosNLI,
  Civil Comments, Measuring Hate Speech, STS-B). [InnerJev][Laya/Vega]
- **Programmatic synthetic data**: labels derived by code from a structured
  sample and rule engine; text realized from the same specification, never the
  reverse. Unit-test labels against the policy; audit with a frontier LLM for
  unambiguity. [NDM][TypedBench][Beveridge]
- **LLM-teacher soft labels** for synthetic documents and relabelled corpora.
  Teacher labels helped (+1.9 points in InnerJev's ablation); soft labels over
  hard made no measurable difference there. Accept a teacher label only if the
  teacher's top option matches the label under two independently shuffled option
  orders; blend original and teacher targets 7:3. Teacher bias is inherited and
  more student data does not remove it; temperature calibration fixes scale, not
  bias. [InnerJev][Jeva][TeacherSupervision]

Hygiene:

- Exact and near-duplicate checks against every evaluation set (Beveridge:
  remove exact copies and 13-word shingle overlap >= 50%); never split families of
  near-identical cases between train and test; held-out templates, formats and rule
  wordings for generated tests. [Beveridge][TypedBench]
- Source license gate: nothing whose terms forbid commercial use in released
  models. [Beveridge]
- Balance primitives and option counts; keep long inputs and large option sets
  (up to 255) in the mix; shuffle option order when rendering training examples
  (cheap defense-in-depth). [TypedBench][Beveridge]
- Label noise: symmetric noise of 20% costs ~3.4 points and 40% ~8.7 points on an
  encoder; confusable-pair noise at 20% costs ~7.4 points and flips confidence
  from over- to under-confident. Budget label quality; do not assume noise is
  free. [RowsNoise]
- Shortcut audits: state-only / options-only classifiers must not beat the prior
  by 10+ points; option names must not leak into state; check position-index
  selection with chi-square over shuffled orders. [TypedBench]

Curriculum (staged, each stage starts from the previous weights):

0. **Heads only** on the frozen body, so heads start reasonable before the body
   moves. [NDM]
1. **Format**: public classification / intent / inference converted to the
   contract plus procedural generators for Choice, Score, Noul. [NDM]
2. **Reading descriptions**: synthetic requests routed through fictitious label
   sets so no target label appears; teaches reading option descriptions
   zero-shot. [NDM]
3. **Target domain**: domain data plus replay of earlier stages; a reserved set
   of target nodes/labels is never asked in training for measurement. [NDM]
4. **Final readings**: refit final linear heads on cached vectors with a small
   labelled development set, cross-validated; adopt only if a pre-registered
   test set improves. [NDM]
5. **Long inputs and large candidate sets**; then a retention/replay stage.
   [Jeva][NDM]

Soft-scale expectations: an encoder fine-tune reached 74.3% with 5% of a
2,818-row pool, 84.8% with 50%, 86.9% with 100% (in-distribution generator); seed
spread at 20% was 1.6 points. Plan for thousands of labelled rows per domain
and prefer more data before architecture tweaks. [RowsNoise]

## 5. Inference, serving and optional tracks

### 5.1 Serving

- One request = one packed sequence (state + questions + options, physical order
  questions first). Output distributions; all formatting in code.
- Cache the state block's keys and values across slices, tree descent or repeated
  calls; a follow-up question then pays only its own tokens. [NDM 4.6]
- Length-aware token-budget batching; measure p50 and p95, not only mean.
- CUDA graph replay and candidate-token projection only after an answer-level
  audit: in DFIP, graph replay changed Clef's probabilities and confidence
  thresholds while preserving argmax choices; Decider got 2.47x and Clef 1.45x on
  short resident requests, but gains reversed under irregular arrivals.
  [DFIP]
- Count of forward passes per request is 1 regardless of question count; adding an
  option costs one gather + MLP (+ set head) after encoding. [NDM][Laya/Vega]
- No trust placed in confidence alone: serve `probabilities`, `coverage`,
  `abstain`, and optionally `prediction_set`; thresholds belong to the caller's
  policy. [RiskBudget][NoPromise]

### 5.2 Option-memory bank mode (`bank`, phase 2)

For large, recurring option catalogs (tools, intents, page elements):

- Encode each option **independently** of the request and store its vector plus
  projected keys/values per layer in an option bank; the request gathers entries
  in current option order and a small decision block lets the question/state
  attend to them. Cache key = (checkpoint, template, option text).
  [Jeva 3.1, 3.2, 3.4]
- Jeva's instance: one decision block, 8 heads, width 768, option memory
  `(u_i, {k_l, v_l})`, marginal cost linear in `K`; 13.37M trainable parameters
  on top of Qwen3.5-4B with rank-64 LoRA; 0% order flips. [Jeva]
- **Trade-off:** bank mode makes options request-independent (needed for
  caching) and therefore options cannot attend to the state. Joint mode
  (section 2) lets option tokens attend to state and question, which generally
  helps accuracy. Ship joint mode as default; `bank` for catalogs where reuse
  dominates. Do not claim both properties at once.

### 5.3 Two-pass and test-time compute (optional, off by default)

- **Runoff** (order-invariant second pass, no training): score each option alone,
  keep a few candidates, compare them in listings where each candidate takes
  every position; two passes. 0 answer changes under shuffling vs 9.3% for
  cyclic averaging; roughly equal accuracy and 3-4x faster with 20 options.
  [Runoff]
- **P(Yes) search**: have the frozen model rate a proposed complete answer by
  its probability of answering "yes" to "is this correct?", and search edits;
  15x on logic puzzles, +4 to +13 points across four models (incl. Jev via API).
  [P(Yes)]
- **Thinking mode**: let a frozen reader generate scratch notes for hard items,
  then run the decision model again with notes appended. Vega: JevBench-Open
  65.4% -> 81.4% at 45-50 s/item vs 25 ms, requiring separate recalibration
  (ECE 0.05-0.10). Only for asynchronous, high-stakes use. [Laya/Vega 8.9]
- Trigger only from calibrated uncertainty/coverage, and evaluate cost/accuracy
  per request class. [RiskBudget]

### 5.4 Trust mode (optional, for untrusted evidence)

For policy-controlled decisions where external evidence may contain injected
instructions [TrustJev]:

- Keep trusted policy `P` and untrusted evidence `D` in separate blocks; each
  candidate appears twice (`C_k^A` policy-only, `C_k^D` with evidence) on one
  shared backbone. Attention permissions: policy tokens see `P`; `C_k^A` sees
  `P` and itself; evidence sees `P` and `D`; `C_k^D` sees `P`, `D` and itself.
  No candidate sees another candidate. Logical positions are assigned per
  context so evidence length never shifts policy positions.
- Policy score `a_k = A([p, u_k, p*u_k])`; evidence budget
  `beta = B(K) * sigmoid(G([p, mean_k u_k])) > 0`, both computed only from
  trusted inputs. Evidence correction `r_k = beta * tanh(e_k - mean_j e_j)`
  with `z_k = a_k + r_k`. Centering removes the shift; budget bounds the move.
- Training: paired supervision (facts-preserving instruction insertions keep the
  answer; edits that change the correct answer change preferences) and authority
  supervision (policy dominates when sufficient; evidence decides when policy
  needs facts). A 0.6B instance reached the best mean Balance over 14 baselines
  and 95.77% correct on authorization attacks vs 80.98% strongest baseline.
- This is a separate mode/head; do not silently mix its candidate duplication
  with the default attention mask.

### 5.5 Accepted-answer feedback and continual updates (phase 3)

- Store accepted/revoked decisions as bounded channels above a frozen scorer:
  Jev-DLC keeps evidence about recurring action identity plus a directed
  preference between preferred and rejected choices, adds no scorer call and no
  backward pass; 44.83% user-macro accuracy on TCPA-Repeat, +2.43 points over
  Recent-4 replay, 56.07% after >= 2 feedback events. [Jev-DLC]
- Vega's fitted per-question heads (PCA to 128 dims + multinomial logistic
  regression, from ~6 examples, 5-fold validated, ~14 microseconds) and
  self-supervised port fits on unlabelled domain text (banking77 0.319 -> 0.853
  after attaching and 2,000 labels) show the cheap end of domain adaptation.
  [Laya/Vega 9.1]
- Gain-gated adaptation: accept any update only if a held-out check shows
  significant gain with no loss on earlier regimes; KL anchors and temperature
  scaling reduced ECE under shift from 0.289 to 0.087 in SHIFT-Jev; on its 4B
  model the conservative gate trailed baselines by 0.4-1.4 points, so tune the
  gate, not just the method. [SHIFT-Jev]

### 5.6 Decoder / looped track (optional Brizolite-D)

If the encoder plateaus on accuracy and compute allows a decoder:

- Qwen3.5-class base + LoRA (rank 16-64) + pointer head / set-aware decoder
  readout as used by Kev, OpenJev, Jeva, LEV; 0.8B-27B family. [Kev][OpenJev][Jeva][LEV]
- **Adaptive depth only on a natively looped backbone** (Ouro, Nanbeige4.2):
  one checkpoint read after every loop step, per-depth temperatures, stopper
  predicts agreement with the deepest readout (no labels needed; threshold at
  >= 98% agreement) [LEV]. Retrofitted loops on Qwen3.5-0.8B gave no gain
  (gates ~0.006) [LEV App. A.3].
- Do not bolt loops onto the encoder; this is a different backbone.

### 5.7 Formalizer and multi-step

- When the caller has no fixed option list, a separate small candidate formalizer
  generates and validates candidates; the decision model only selects among
  them (CALVIN-D success 11.8% -> 52.6% with a fine-tuned formalizer; 11% vs 46.5%
  for generic vs formalized poses). [Formalize]
- One-pass limits: a decision model cannot decide what requires writing out
  intermediate steps; accuracy on records with 16 updates of one user falls to
  53-80%; it follows stale summaries and its confidence does not flag errors
  inherited from stale state. Pair it with verification, retrieval, or a
  reasoning model; do not promise System 1 will cover those cases. [What Can't Jev Decide]
- Energy-landscape decision engine over a frozen reader (Vega) and hidden-state
  vetoes for record-vs-observation conflicts (EVIGATE: probes AUROC 0.77-1.00,
  veto adds no forward pass, 0.04-2.0% latency) remain research options, not core.
  [Laya/Vega][EVIGATE]

## 6. Evaluation plan

Measure all of the following per checkpoint; keep raw responses and request
payloads.

| Dimension | Tests | Primary metrics | Source |
|---|---|---|---|
| Typed accuracy | Choice, Noul, Score across domains | accuracy, macro-F1, chance-corrected capability, exact/off-by-one | [JevBench][TypedBench][EvalJev] |
| Calibration | held-out in-domain and per schema | ECE (pooled and bucket-macro), ECE / null-ECE ratio, Brier + decomposition, NLL | [TypedBench][Recalibrate] |
| Framing robustness | paraphrases, criteria variants, adversarial wordings | median accuracy, [min,max] range, JSD, flip rate | [TypedBench] |
| Order and option set | permute options; add irrelevant/duplicate options; remove options | flip rate, switch rate, probability drift, switch-to-added rate | [Prism-1][TypedBench] |
| Question isolation | vary co-asked questions (2-20), order, count | answer change rate | [NDM][Coherence][TypedBench] |
| Probability coherence | negation, option merge, threshold monotonicity, conditioning | REP, BAT, MEA, LOG, CHO (pass within 0.05) | [Coherence] |
| Exact probabilities | procedurally constructed gold distributions, equivalent renderings | TV error, representation sensitivity, cross-primitive consistency | [Sys1Cal] |
| Selective prediction | risk-coverage; abstain; handoff | AURC, coverage at <=5% risk, actual risk vs target | [TypedBench][RiskBudget] |
| Ordinal behaviour | severity ladders, 3/5/10-level rubrics | RPS, monotonicity, Spearman across rubrics | [TypedBench] |
| Cost-sensitive value | asymmetric cost matrices | realised cost per 10^4 decisions; cost(argmax) - cost(Bayes) | [TypedBench] |
| Robustness | distractors, typos, homoglyphs, label noise, none-correct, prior shift | accuracy change, abstain/OOS AUROC, AUROC | [TypedBench][SHIFT-Jev] |
| Scale | K=2-255 options; state length 128-30k; many questions | accuracy, p50/p95 latency | [TypedBench][TypedBench] |
| Efficiency | resident and live timing, memory | p50/p95 ms, $/1000 decisions, VRAM | [JevBench][DFIP] |

Mandatory structural checks before any accuracy number is quoted:

- Permutation flips must be 0 by construction (with exact arithmetic); if not,
  the mask/positions are wrong.
- Removing or adding other questions must not change a question's answer.
- `strict_luce` checkpoints: adding/removing an irrelevant option must not change
  relative probabilities of retained options; default `set_head` checkpoints:
  report the drift and do not claim Luce.
- Slicing a request's options across sequences must reproduce the full-tree
  answers.
- State-only and options-only baselines must stay near prior.
- Every hosted comparison uses the same questions and reports the harness.

Reference numbers to reproduce before trusting the pipeline: NDM-style encoder
with block mask vs pairwise cross-encoder at equal compute; Prism-1 isolation vs
SCQ prompts (SCQ had 12-20% answer changes under one shuffle); Recalibrate's
global-vs-bucket temperature effect (0.143 macro ECE, global worsens to 0.173,
per-bucket 0.073). [NDM][Prism-1][Recalibrate]

## 7. Ablations to run (in order)

1. Attention structure: full bidirectional (no block mask) vs pairwise
   cross-encoder vs prefix-tree block mask at matched compute. [NDM]
2. Set head on/off; order invariance, Luce/IIA, accuracy cost (~0.9 points on
   Gemma in Prism-1; block mask beat pair cross-encoder in NDM). [Prism-1][NDM]
3. Marker readout vs `[MASK]` probes vs mean pooling. [NDM][Laya/Vega]
4. `facts` module off vs value features only vs full rule engine + recursive
   core + exact Noul path. [Beveridge]
5. Coverage head vs softmax with "none" option; open-set null AUROC. [Jeva]
6. Temperature: none vs one global vs per-type vs per-(type, K-bucket). [Recalibrate]
7. Loss auxiliary: Brier/spherical/RPS on top of CE; logit floor. [NDM][Laya/Vega]
8. Teacher labels on/off; soft vs hard; acceptance check on/off; teacher size.
   [InnerJev][Jeva][TeacherSupervision]
9. LoRA vs head-only vs full body; LoRA rank. (InnerJev: head-only gave no gain;
   LoRA drove it; ranks 16-128 similar.) [InnerJev]
10. `bank` mode vs joint mode on catalog workloads: accuracy, cache hit rate,
    latency per new option. [Jeva]
11. Runoff / P(Yes) second pass for uncertain requests: accuracy gained vs
    latency multiplied. [Runoff][P(Yes)]
12. Calibration transfer: train on synthetic, test on real; shrink T; LTT vs
    empirical thresholds. [NDM][RiskBudget][NoPromise]

## 8. Build order

| Milestone | Deliverable | Exit check |
|---|---|---|
| M0 | Harness: request format, prefix-tree packing, mask, logical positions; TypedBench-style generator; permutation/isolation tests; metric code | 0 flips; isolation and slicing tests pass; gold-free smoke set runs |
| M1 | Brizolite-E baseline: ModernBERT-small/base, markers, scorer, CE; temperature per type | beats chance on generated suites; pooled/bucket ECE reported |
| M2 | Coverage head + open-set Noul + conformal/LTT thresholds; `facts` module | null AUROC; coverage near nominal; risk <= target under LTT |
| M3 | Data engine + curriculum + teacher-distilled synthetic; narrow-domain fine-tune; `set_head` on/off | beats M1/M2 on held-out domain at equal data; ablations 1-8 recorded |
| M4 | `bank` mode, KV cache, batching; DFIP-style serving audit | cache hit and latency curves; answers unchanged under caching |
| M5 | Optional: Trust mode; decoder/looped track; second-pass policies; feedback channels | all structural checks still 0; mode-specific guarantees measured |

## 9. Risks and things that would change the design

- **Fresh preprints.** Every cited paper is weeks old and unreviewed; numbers
  are self-reported. Reproduce the three cheapest invariants (block mask,
  permutation/Luce, per-bucket temperature) on our data before building on them.
- **Calibration does not transfer.** Re-audit per schema, per locale, per option
  count. A single temperature hid opposite errors in different buckets.
- **Teacher bias is inherited.** Distillation cannot fix a biased teacher; check
  against realised outcomes, not only teacher agreement.
- **Data is the bottleneck.** Encoders are data-hungry; NDM/Beveridge invest
  heavily in synthetic generators and curation. A model with weak data will lose
  to a simpler baseline.
- **Set head breaks Luce.** If a workload needs option-set independence (dynamic
  catalogs), switch to `strict_luce` and accept ~1 point or less accuracy; do not
  mix claims.
- **Encoders vs decoders.** Decoders currently lead zero-shot accuracy but are
  10-100x more expensive per call and scale poorly with options/questions; the
  encoder choice is a bet that data + decision-native structure wins for the
  fast-decision niche. If M3 cannot beat the decoder track on target tasks,
  switch the core to Brizolite-D (section 5.6).
- **Multi-correct questions are unsolved.** Thresholds find at least one correct
  option in ~98% of lists but exact sets only 39-65%; identical duplicates get
  17-79 point gaps. Do not promise multi-select.
- **One-pass limits are real.** Reasoning-heavy or multi-update state needs an
  external loop (section 5.7).

## 10. Paper basis

Every decision above is traceable in [PAPERS.md](PAPERS.md), which lists each
paper's claim, what we adopt, what we reject or defer, and the caveat.
