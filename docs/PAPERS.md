# Paper Pass — System One / Decision Models

Status: reading ledger for [ARCHITECTURE.md](ARCHITECTURE.md), 17 Dec 2026.

How this was built: every paper listed under A-E was opened (full HTML/PDF text
where marked "read in full"; abstract and reported results otherwise). The
non-paper references under F were opened as web pages. All papers are recent
preprints (Sep-Nov 2026) and none has been replicated here. "Adopt" points to
the relevant section of ARCHITECTURE.md. Key numbers are the authors' own.

## A. Decision-native architecture

### A1. Jeva: System One Models from First Principles
arXiv:2610.18773 · Qi Li, Xinchao Wang · read: method, appendix, results.

- Independent encoding of `(type, question, state)` and of each option; option
  vector `u_i` (L2-normalized); option memory stores `(u_i, {k_l, v_l})`.
- One decision block (`L=1`, 8 heads, width 768, SwiGLU) where the state state
  `z` cross-attends to option keys/values with learned temperatures; options
  never change. Permuting options permutes outputs; outputs need no order loss.
  Because scoring is conditioned on the candidate set, Jeva can reverse A/B
  preference when rivals change (violates IIA by design; Proposition 1).
- Coverage: `rho = sigmoid((max_i s_i - b_cov)/tau_cov)`, `p_null = 1-rho`,
  `p_i = rho * q_i`. Prop. 2: adding options below the maximum leaves `rho`
  unchanged; a softmax null over K identical options depends on `log K`.
- Joint loss: `BCEWithLogits(logit(rho), c_y) - sum y_i log q_i` (Eq. 9). Closed
  sets use CE over candidates. Noul = positive candidate; Score = `sum q_i v_i`.
- Results: Jeva-4B on Qwen3.5-4B with rank-64 LoRA, 13.37M new params: 0% order
  flips; Noul Brier 0.0184 vs Jev 0.0342; Score MAE 0.2315 vs 0.3744; Typed
  average 78.30 vs 74.10; BANKING77 K=8 92.05 vs 86.14; MASSIVE K=8 91.09 vs
  84.63; Mind2Web task 79.99 vs 66.26 (Jeva vs Jev 1.13.0).
- **Adopt**: coverage head + joint loss (2.5, 2.7, 3); option-memory bank mode
  (5.2); cache math; "no order-consistency loss" argument.
- **Reject/limit**: set-dependent scoring as default (breaks Luce; only in
  `bank`/default mode where explicit); no question-index embeddings were used by
  Jeva either - keep it that way.
- Caveat: 4B decoder, results from a 13M decision head; reused memory claims are
  on its own harness.

### A2. Prism-1: Position- and Rival-Independent Scoring for System One Models
arXiv:2610.22066 · Teng et al. · read: method, ablations, limitations.

- Formalizes order invariance + Luce's choice axiom. Proposition 2.4: both hold
  in every context iff `R(o) = exp(s(x,q,o)) / sum exp(s(x,q,o'))`, with a score
  depending only on state, question and that one option.
- Prism-1 layout: shared context at positions `0..P-1`; each option is its own
  block starting at position `P`, counting up inside itself; attention mask:
  blocks see context and themselves, never other blocks. Score =
  `log P(yes | h, b_k) - log P(no | h, b_k)`. LoRA, cross-entropy over options;
  no order augmentation, no consistency term.
- Ablations (Gemma 4 12B / Qwen3-8B): SCQ changes 12-20% of answers under one
  shuffle; an added irrelevant option steers 4-34% of decisions. Letting options
  attend to each other costs 5.2 / 2.9 points. Bidirectional prompt answers 23% /
  20% untrained vs 68% for isolated causal blocks. Answer slot preserves axioms
  at roughly equal accuracy. A gated cross-option channel trained to 4% strength
  still moved 0.7-1.0% of answers when an option was added and added no accuracy
  (-0.2 points). Cost of the axiom: -0.9 points on Gemma, level on Qwen.
- **Adopt**: option isolation in mask/positions (2.2-2.3); `strict_luce` mode;
  option-add / shuffle tests (6); "no comparison between options" default in
  strict mode.
- **Limit**: for "odd one out"/"none of the above"-style questions, independent
  option scoring is semantically wrong; hence the NDM set head option. Also
  Prism-1 does not protect the state from injected text.

### A3. Narrow Decision Models: A System-1 Architecture for Calibrated, Typed Decisions
arXiv:2610.25553 · Antunes et al. · read: architecture, calibration, curriculum.

- Prefix-tree serialization (`state -> question -> option`), single bidirectional
  ModernBERT-family encoder under a block attention mask, logical positions:
  siblings share positions and cannot see each other. Propositions: option
  permutation equivariance, question isolation, slicing invariance.
- Markers are reserved unused vocab entries with trainable offsets initialized
  to mean embeddings ("Option:", "Level:"); embedding table frozen; NDM trains a
  110M body, adds 6.4M parameters against 197M frozen embeddings.
- Heads: block vectors from marker hidden states; question vector projects
  `[h_S; h_Qi]`; a 2-layer pre-LN transformer **set head** (width 384, 6 heads,
  no positions, zero-init) compares options of one question; separate adequacy
  reading before the set head (independent of siblings); Noul read from
  instruction + state. Choice/Score share a relative scorer.
- Calibration: sum of two strictly proper rules (log-loss + Brier/RPS);
  temperature per primitive + Noul bias; guards for separable calibration sets;
  domain temperature shrunk to synthetic in log space; abstention prior shift by
  `logit(pi_prod) - logit(pi_cal)`; selective thresholds on adequacy / top
  probability; mentions LTT/conformal risk control for real data.
- RL vs supervised: REINFORCE with `r_a = c_a - p_a` equals half the negative
  Brier gradient; direct scoring reaches the same optimum without sampling
  variance when labels are known. Accuracy-only rewards (0/1) drive overconfidence.
- Curriculum: heads on frozen body -> format/public data -> fictitious label
  sets (description reading) -> target domain + replay -> refit linear heads.
  Data rule: labels produced by code from a structured spec; text realized from
  the spec. Cost: single encoder pass per request vs `sum K_i` for pairwise.
- **Adopt**: almost all of section 2 (tree, mask, positions, markers, set head,
  vector layout, coverage/adequacy, loss, curriculum); the RLCD equivalence
  argument (2.7).
- **Deviate**: drop question-index embeddings to keep strict isolation (NDM uses
  16 learned slots); physical layout puts questions first for truncation safety.
- Caveat: small validation on public/fictitious data; final model not widely
  benchmarked here.

### A4. Beveridge: Open Weight System One Decision Models with Calibrated Probabilities
arXiv:2611.18655 · Sathiskumar Jothi · read: models, data, training, results.

- Beveridge-Large-C: ModernBERT-large (394.8M) + 3.5M decision network; 398.3M
  total. All questions/options placed **before** the 4096-token document so they
  are never truncated; up to 15 questions (learned index slots 16).
- Typed value features: parser for money/date/time/number; 22 features per
  value (one-hot kind, signed log magnitude, date ordinal, 16 Fourier features);
  zero-init linear adds to token embeddings.
- Exact facts from a rule engine (`cmp, pair, sum, count, window, run`; 8 numeric
  features, kind, exact bit/count; no learned params); fact vectors combine
  features with encoder states of referenced spans.
- Decision network: question vectors + evidence attention over the document; one
  transformer layer (width 256, 8 heads) applied 3x with shared weights, gated
  updates + halting head; final distribution is halting-weighted mixture; exact
  yes/no path selector over facts; option scorer `MLP([z; o; z*o])` + operator
  term; temperature per question type.
- Training: CE at each recursive step weighted by halting probability +
  `0.01*KL(halting || geometric prior)` + `0.5*selector loss`; two rounds (18,060
  then 8,084 steps); contamination removal (13-word shingle >= 50%); non-commercial
  sources excluded.
- Results: 93.0% on operations-document benchmark vs 91.1% best of five LLMs and
  87.9% commercial System One API; ECE 0.029; 76% of decisions auto-handed at 95%
  accuracy; 4.9 ms H200, 60 ms 14-core Apple M4 Pro CPU.
- Also: Beveridge-Pro-C adapts Gemma 4 26B-A4B with LoRA (11.49M adapter params)
  scoring option letters; >26 options via tournament; Pro-C-Web raises browser
  step accuracy 49.4% -> 98.2% on unseen site types.
- **Adopt**: facts module (2.4), physical order questions-first (2.2), 3-step
  shared recursive core + halting, exact yes/no selector, option-scorer form,
  contamination/license hygiene (4), recursive-core losses.
- **Limit**: 4,096 tokens; 15-question cap via index slots conflicts with strict
  question isolation; tournament for >26 options is a different interface.

### A5. From Laya to Vega: Open Non-Autoregressive Decision Models with Calibrated Probabilities
Preprints 202611.0781 · Nandakishor M, Anjali M · read: Laya 4-5, Vega 8-9.

- **Laya**: 421M bidirectional encoder (ModernBERT-large; 322M mmBERT-base
  multilingual; a ModernBERT-large typed-decisions fine-tune). Sequence:
  `[CLS] <type> question: <instructions> [SEP] [MASK] opt0 [MASK] opt1 ... [SEP] <state> [SEP]`.
  `[SEP]` partition boundaries separate instructions/options/state (limits prompt
  injection); `[MASK]` before each option is an attentional probe. Option text
  `label: description` capped at 48 tokens, head budget 192-256 tokens.
- Laya decision head: type embedding + 2-layer pre-LN transformer encoder
  (d/64 heads, 4d FFN, dropout 0.1; 26.5M at d=1024); gather `[MASK]` vectors;
  MLP scores one scalar per option; softmax with T fitted per (type, K-bucket
  {2},{3-5},{6-10},{11+}). Parallel layout variant (options share position ids,
  cannot attend to each other) exists but no released checkpoint uses it.
- RLCD: reward = log score (floor ln 1e-4 = -9.21) + 0.5 * spherical - 1[Score] *
  RPS; Gaussian logit perturbations G=8, sigma annealed 1.0 -> 0.3; group-mean
  baseline (GRPO-like); no supervised term in base training. Two lr groups
  (encoder 3e-5, head 3e-4). In Vega, a settle penalty on residual kinetic
  energy was removed: forcing stillness cost accuracy (removing it was worth
  +1.0 points vs +0.4 / +0.1 with the penalty at weight 0.03 / 0.1).
- **Vega**: frozen instruction-tuned reader (0.8B-27B) + 14M-31M learned
  dynamical decision engine. World latent (state only, 256-d), probe (question,
  64-d + type embedding), impulse (final token, 64-d); MLPs emit initial particle
  position `z0` and momentum `p0` in 64-d. Each option is a Gaussian well: centre
  `c_k`, depth `a_k` (log clamped [-4,4]), width `0.3 + softplus`; Score wells lie
  on a learned 1-D rail (ordinal errors = small displacements). Potential
  `U(z) = 0.5*kappa*||z||^2 - sum a_k exp(-||z-c_k||^2 / 2 sigma_k^2)`, kappa
  init 0.05; diagonal state-space thermostat (32 modes 0.5-4.0) emits step size
  (max 0.5), damping, bounded force `0.1*tanh`; damped symplectic Euler, <= 12
  steps, early exit; readout = Boltzmann occupancy; 0.7 points from integrating
  vs reading `z0`; Lyapunov loss keeps dynamics dissipative. Supervised training
  on cached reader features (4B engine: 2,930 steps, 4.7 min inside 2.8h wall;
  extraction dominates).
- Vega calibration/trust: thermal temperature conditions on particle diagnostics
  (`log(1+KE)`, `log(1+dist to nearest well)`, `step/12`, `log K`); NLL 0.3876
  vs 0.3960 for scalar; split conformal per type alpha 0.1/0.05; 90% sets cover
  89.0-90.3%; abstain threshold; `unbound` OOD flag (not validated as detector:
  fired on 71% of normal banking77 rows).
- Results: ECE 0.010-0.021 across readers on 50,676 held-out records; 76.5/79.1/
  81.1% (0.8B/4B/27B); thinking mode 2-pass 65.4 -> 81.4% JevBench-Open at
  45-50 s/item. Fitted per-question heads: PCA 128 + multinomial logreg from ~6
  examples, 14 microseconds; banking77 0.319 -> 0.853 after domain attach + 2,000
  labels. vega-U port fit attaches new readers on unlabelled text.
- **Adopt**: `[SEP]` boundaries + probe layout (2.2); per-bucket temperatures (3);
  conformal sets (3); typed-decisions checkpoint idea; fitted heads / domain
  attach (5.5); thermal temperature as optional later; thinking mode and unbound
  caveats (5.3).
- **Limit**: Laya's released checkpoint is zero-shot weak (36.2% typed-decisions;
  later fine-tune 76.6) and fails on multi-error outputs; length 512-8192; 14%
  padding/bucketing weakness. Its RLCD is expensive relative to direct scoring
  when labels exist.

### A6. TrustJev: Separating Policy Authority from Untrusted Evidence in LLM-Based Decisions
arXiv:2610.34826 · Xu et al. · read: method III.

- One shared Transformer; trusted policy `P` and untrusted evidence `D` separated;
  each candidate occurs twice (`C_k^A` without evidence, `C_k^D` with evidence) in
  one sequence: `P, C_1^A..C_K^A, D, C_1^D..C_K^D`.
- Attention permissions at every layer (Table I): policy -> policy; `C_k^A` ->
  policy + self; evidence -> policy + preceding evidence; `C_k^D` -> policy +
  evidence + self; no candidate sees another candidate. Position ids assigned per
  logical context so evidence length never shifts `C_k^A`.
- Policy score `a_k = A([p, u_k, p*u_k])`; evidence budget
  `beta = B(K)*sigmoid(G([p, mean_k u_k])) > 0`; evidence representation
  `d_k = 0.5*d_pool + 0.5*d_ctx`; correction `t_k = W_e[p,u_k,d_k] + b + W_x(p*d_k)`,
  `e_k = v_e^T GELU(t_k) + b'`; centered `r_k = beta*tanh(e_k - mean e)`;
  final `z_k = a_k + r_k`. Centering + tanh bounds the evidence contribution.
- Training: paired supervision on final scores (facts-preserving instruction
  insertions keep answer; edits changing correct answer change preference);
  authority supervision on policy scores (leave room only when policy can't
  decide). 0.6B beats 14 baselines: best mean Balance; 95.77% vs 80.98% on
  authorization attacks.
- **Adopt**: trust mode (5.4); marker escaping; the general pattern "untrusted
  text is a bounded correction, never the policy".
- Caveat: report only on its own attack/authorization suites; needs paired
  counterfactual training data; doubling candidate slots costs compute.

### A7. Consider, Then Choose: Order-Invariant Decisions in System One Models
arXiv:2610.18233 · Huang et al. · abstract + reported results.

- Order dependence is large (grows with K); averaging cyclic shifts (9.3%
  changes) does not remove it. Most flips happen when the model is unsure among
  the top few options even though the listwise answer looks confident.
- **Runoff**: score each option alone -> keep a few candidates -> compare them in
  listings where each candidate takes every position; two forward passes, no
  training, order-invariant by construction. 0 changes under shuffle; accuracy
  about equal; 3-4x faster than cyclic averaging with 20 options; wrapping 8
  models removes order dependence on 5 benchmarks (cyclic changes up to 15.4%).
- **Adopt**: optional two-pass mode (5.3); diagnostic mindset: measure order
  dependence separately from confidence.

### A8. LEV: Thinking Fast and Deep with Looped Decision Models
arXiv:2610.20951 · read: method, results, appendices.

- Decision backbone + pointer head `z_k = (W_K h_k)^T (W_Q h_dec)/sqrt(d_p)`,
  `p = softmax(z/T)`; questions after state, options wrapped in delimiters with a
  `<decide>` token; block-causal mask with positions restarting after state.
- Native looped backbone (Ouro, Nanbeige4.2): one stack runs `R=4` times; shared
  pointer head and LoRA read options after every step; loss averaged over steps
  at T=1; one fitted temperature per depth. Serving at depth `k` costs about
  `k/R`.
- Stopper: logistic regression per depth predicts agreement with the deepest
  readout (`y_k = 1[o_hat^(k) = o_hat^(R)]`); features from depths k and k-1
  (top prob, margin, entropy, equality of answers, KL, prob change, log K, k);
  fitted without labels; threshold chosen for >= 98% agreement with deepest
  answers. On-demand depth saves 15-24% compute at < 1 point accuracy cost;
  a 2.6B model goes from 63.2% (depth 1) to 76.2% (depth 4) on JevBench; 1.4B and
  3B are 5.4-8.8 points above dense models at equal <50 ms latency.
- **Negative result**: retrofitting loops onto Qwen3.5-0.8B (ReZero gates on
  layers 8-15, rank 16) gave no gain; gates stayed ~0.006. Needs native looped
  pretraining.
- **Adopt**: optional brizolite-D track (5.6); use "agreement with deepest
  readout" as a model-internal uncertainty signal for depth decisions.
- Caveat: looped pretrained backbones are scarce and large; not a v0.1 path.

### A9. P(Yes): 15x Improvements via Test-Time Scaling of Decision Models
arXiv:2610.25474 · Stambler · abstract.

- Test-time search on frozen decision models without training: show a complete
  proposed answer, read the model's probability of saying "Yes" to "is this
  correct?", search edits (single-field or joint) for higher-rated answers.
- 128 logic puzzles, Qwen3.8-27B: 2 -> 30 perfectly correct puzzles; per-blank
  accuracy 27.8% -> 48.5%. On 47 shared puzzles per-blank accuracy +4.0 to +13.0
  points across StartLux Instant, Perplexity Decider, Clef, and Jev (API).
- **Adopt**: optional second-pass policy for uncertain/high-value items (5.3).
- Caveat: search helps most where a verifier-like "is it right" signal aligns
  with correctness; expensive; not for interactive latency.

### A10. Releasing the Inner Jev: A Simple Recipe for Open Decision Models
arXiv:2610.17205 · Geuter et al. · read: method, ablations, results.

- Zero-shot letter readout: JSON state/question/options labeled A-P; softmax over
  logits of letter tokens at the last prompt position. Uses the model's own
  instruction-tuned letter rows (no new head needed).
- Decision head correction: `z = W_0 h + A*std(h) + b` (std fixed from training
  data; `A,b` start at zero; Gemma keeps final logit soft-capping c=30). LoRA
  rank 32 on all attention/MLP projections; lr 2e-5 LoRA, 1e-4 head, 400 steps,
  65,536 tokens/step; shuffle options during training; no RL or auxiliary losses.
- Data: 417,825 questions (300k decider mixture, 30k soft human labels each of
  Civil Comments / Measuring Hate Speech, STS-B, ChaosNLI, ~50k LLM-teacher soft
  labels). Calibration: one temperature per question type on 3,884 held-out
  questions; restrict T >= 1; Gemma zero-shot T = 6.0 choice, 7.2 yes/no; raw
  letter readout overconfident (Capability 72.9 -> 79.6 after T).
- Results: zero-shot Gemma 4 31B 79.6 Capability vs Jev 80.1; trained 84.4
  (+4.8), JevBench-Open 80.1, held-out 7-set macro 89.0 vs Jev 88.0; ECE 0.047 vs
  0.066. LoRA drives gain (head-only on frozen body 78.9, no gain over zero-shot;
  LoRA-only 84.9); instruction tuning essential (base Gemma after training 70.3);
  teacher labels +1.9; soft vs hard no measurable difference; LoRA ranks 16-128
  similar; order-invariant encoding and alternative losses no clear benefit on
  Qwen3.5-4B.
- **Adopt**: baseline "letter-logit" readout as a cheap strong reference; LoRA
  recipe and hyperparameters starter; temperature-per-type guard T>=1; teacher
  label value and hard-vs-soft finding; instruction-tuned backbone requirement.
- **Limit**: 16-option cap for letter readout; no option isolation; calibration is
  per type only (no per-K buckets).

### A11. Intern-Decision: Efficient Multimodal Decision Making with Autoregressive Masked Language Modeling
arXiv:2610.22131 · Zhu et al. · abstract.

- 0.8B / 2B / 4B multimodal decision models; structured choice as next-token
  prediction over masked decision fields inside a complete assistant JSON
  skeleton: one placeholder per field; ground-truth symbols appear only in
  supervision; all fields evaluated in a single causal forward pass using the
  native LM head.
- 4B: 90.02% unweighted average over 7 suites vs Jev 88.74; 44.16 ms for 3 fields
  at 289 tokens on RTX 4090 (~33-34 ms small models). Temperature scaling cut
  Brier 0.628 -> 0.550, ECE 0.213 -> 0.089. Confidence handoff on JevBench-Hard:
  82/111 -> 97/111 routing 42 items to a bigger model.
- **Adopt**: alternative readout pattern (masked JSON placeholders + LM head) as a
  reference/decoder-track option; it shows no separate head is mandatory.
- **Limit**: uses native LM head (no option isolation for letter positions),
  expands a vocabulary distribution, JSON skeleton consumes tokens.

### A12. FunDM: Cheap & Label-Free Decision Models from Frozen Language Models
arXiv:2610.17175 · Ujjawal K. Panchal · abstract.

- Label-free distillation: small decision head over first 24 of 36 layers (skip
  LM head) learns the full model's answer probabilities with KL divergence on
  unlabeled questions; one backbone pass reads question + all options together.
- 75.0% vs 75.7% full model over 8 benchmarks (~99% of accuracy); 1.56-1.57x
  batched vLLM throughput, ~1/3 lower peak GPU memory than full model.
- **Adopt**: cheap reference/ensemble member; "distill the teacher's probabilities
  without labels" for a baseline; not for core encoder (we train from labelled
  data).
- Caveat: same readout architecture limitations; depends on the frozen model's
  zero-shot ability.

### A13. System X: An LLM Decision Model That Replies from Its Own KV Cache
arXiv:2610.25456 · Bukhari et al. · abstract.

- Adds a `REPLY_WITH_TEXT` option to the LLM-as-Jev readout; when it wins or
  confidence is low, the same model continues from the decision's KV cache
  (no prompt re-prefill). Qwen3-0.6B LoRA; JevBench accuracy flat (55.4% ->
  54.5%, p=0.87) while ECE fell 0.292 -> 0.169; Bitext routing 98.3%; cache reuse
  saves 15-37% latency on M4 Pro; v4 (Qwen3-1.7B) JevBench 55.0 -> 61.0, latency
  savings 17-39%. Failure modes: state conflicts, unsupported reply details.
- **Adopt**: pattern for hybrid "decision + explain/act" systems later (5.1);
  cache reuse of the shared prefix.
- **Reject for v0.1**: text replies violate the System One contract.

### A14. Geometry-Calibrated Conformal Abstention for Language Models
arXiv:2604.27914 · title only (not consumed) · noted as prior art for conformal
abstention. Not used; Vega gives the applied recipe.

## B. Training, calibration, data

### B1. Teacher Supervision, Fixed Representations and Calibration: Exact Risk Calculations for Candidate-Scoring Decision Models
arXiv:2610.26797 · Sudjianto & Burakov · abstract.

- Analyzes three ingredients: soft targets from a larger teacher, a frozen
  pretrained backbone, temperature calibration (Gaussian/probit surrogates).
- Student inherits teacher bias; more student data does not remove it and
  agreement with the teacher does not reveal it. Fixed representation reduces
  risk only below an explicit sample-size threshold. In a probit model temperature
  scaling removes all excess risk only when the teacher's coefficient has the
  right direction; otherwise residual remains, invisible to calibration
  diagnostics. Under Luce's axiom, candidate scores are coherent across
  refinements of an event iff they aggregate by log-sum-exp. Real case: 231,521
  CFPB complaints; student trained on teacher probabilities ends at teacher's
  decision cost while student trained on outcomes goes 8% below it; 30B zero-shot
  worse than teacher after recalibration; departs from coherence by 17.5
  decibans.
- **Adopt**: prefer real outcomes/hard labels for the final objective where
  available; verify teacher direction; coherence-as-log-sum-exp check; don't
  over-trust frozen features; evaluate against realized outcomes.
- **Caveat**: theoretical surrogates; one real dataset.

### B2. Recalibrating a Typed-Decision Model in an Afternoon
arXiv:2611.16499 · read: abstract (five-step recipe).

- Laya held-out: pooled ECE 0.073 but bucket-macro ECE 0.143; 12-option bucket
  overconfident +0.22, 3-5-option bucket underconfident -0.05 (cancel out).
- One global temperature made pooled ECE worse (0.173); cross-fitted
  temperature per bucket brought macro-ECE to 0.073 (0.078 over 10 folds),
  0.089 with 10 labelled items/bucket; held-out one of 7 eval sets gives 0.099.
  Confidence-only maps (Platt, histogram, isotonic) need >= 20 (Platt) or ~320
  per bucket to approach temperature.
- After refit, a 10% error gate answers 46.3% at 10.5% error vs 6.9% on published
  confidences; but one cut-off per bucket on published confidences already answers
  45.4%, so most gain comes from separating buckets. Stored 12-option
  temperature 0.1006 was clamped to 0.5 at runtime.
- **Adopt**: per-(type, K-bucket) temperatures; report pooled and macro ECE; fit
  with cross-validation; >= 10-20 items per bucket minimum; don't rely on global
  T; store fitted values unclamped.
- Caveat: one synthetic/LLM-labelled generator, in-distribution test.

### B3. How many LLM-labelled rows does a decision encoder need, and how wrong can the labels be?
arXiv:2611.16498 · abstract.

- Laya ModernBERT-large fine-tunes on 2,818-row pool; held-out 1,065 in-dist
  items: 69.4% base -> 74.3% (5% rows) -> 84.8% (50%) -> 86.9% (100%); plateau
  not pinned; seed spread at 20% rows 1.6 points. Label noise: 10% symmetric no
  detectable change; 20% costs 3.4 points; 40% costs 8.7; 20% confusable-pair
  noise costs 7.4 and moves model over- to under-confident. At full size Laya is
  +0.9 points over TF-IDF; at 5% rows +21.1.
- **Adopt**: data-budget expectations and noise tolerance (4); don't tune on
  differences smaller than seed spread; prefer more curated rows over label noise.
- Caveat: one generator, one backbone, mostly one seed.

### B4. Calibration and Risk-Budgeted Decisions with System One Models
arXiv:2610.19811 · Messoudi & Mansar · abstract.

- Setting: binary decisions without human deferral, conservative default when
  uncertain, control false-omission risk within the auto-action subset.
- Across six datasets (moderation, safety, reranking): naive threshold selection
  exceeds target risk in roughly half of settings; Learn-Then-Test (LTT) does in
  7.8%. Argues a probability-like interface is insufficient for deployment
  guarantees; risk-budgeted selection trades useful action against observed
  error.
- **Adopt**: LTT for gates (3); report realized risk, coverage, and cost;
  no bare thresholds in production claims.

### B5. SHIFT-JEV: Certified Abstention and Gain-Gated Continual Adaptation for LLM-Based Decision Models under Distribution Shift
arXiv:2610.34329 · Saeed et al. · abstract.

- Risk score per decision from uncertainty, format and option-consistency
  signals; certified abstention thresholds via Learn-Then-Test; drift and
  label-shift detectors (chi-square on predicted labels detects 95-99% of
  class-prior shifts); model updates accepted only under an expected-gain gate
  testing held-out gain without loss on earlier regimes.
- 10 shifted test environments, Qwen3-0.6B/4B, 3 seeds: fine-tuning with KL
  anchors + temperature scaling lowers ECE under shift 0.289 -> 0.087. At 10%
  target risk, learned uncertainty score exceeds target in 3-5 of 27 env-seed
  tests vs 5-15 for max-probability with same certification and 9-14 for
  conformal sets; drift routing changes little. Continual adaptation reaches
  70.5% on Qwen3-0.6B (above replay/LwF/EWC/fine-tuning) but on 4B the
  conservative gate trails by 0.4-1.4 points.
- **Adopt**: monitoring/abstention/adaptation loop (3, 5.5); predicted-label
  chi-square monitor; gain-gated updates with KL anchors and recalibration.

### B6. Beyond Outcome Rewards: Post-Rationale Distribution Optimization for Selective Prediction in Reasoning Models
arXiv:2609.38850 (linked earlier as "OpenJev-RLCD") · abstract.

- Applies a proper score to the single-rationale answer distribution after each
  sampled rationale (PRDO), no target rationales or confidence labels.
- 0.6B-3.8B models on MMLU-Pro: improves Brier, error ranking and secondary
  accuracy vs budget-matched temperature-scaled GRPO; oracle coverage at 20%
  realized error rises; gains transfer to unseen tasks. Better selective ranking
  can coexist with lower full-coverage accuracy.
- **Adopt**: if RL/post-training is added later, score the answer distribution
  with a proper rule and evaluate selective ranking, not only accuracy.
- Note: this is not the Brier-reward RLCD variant; only a reasoning-model
  analogue.

### B7. Jev-DLC: Decision-Level Continual Learning from Typed Feedback
arXiv:2610.31521 · abstract.

- Accepted/revoked decisions are kept as bounded channels over a frozen scorer:
  persona/action identity evidence + directed preference preferred vs rejected.
  No raw interaction history, no scorer call, no runtime backward pass.
- TCPA-Bench chronological suite: 44.83% user-macro accuracy overall (+2.43 over
  Recent-4 replay); 56.07% after >= 2 earlier feedback events (+7.54 margin).
- **Adopt**: accepted-answer feedback channel design (5.5); open-source continuing
  learning is a gap (Vega's continuous learning is closed).

## C. Systems / inference

### C1. DFIP: Decision-Focused Inference Path for System One Models
arXiv:2610.36804 · Pelaseyed & Zabihi · abstract.

- Systems study on PPLX-Decider, Liquid d1-3B, Clef-Flash, GLiNER2.5-Decide:
  selective CUDA graph replay, candidate-token projection, schema-compatible
  length-aware batching; compared with strengthened native baselines, resident
  and changing arrivals.
- Short Boolean resident speedups: 2.47x Decider across 5 containers; 1.45x Clef
  across 4 of 5 containers (Clef's 5th fails preflight). Liquid tied with
  released compilation; graph replay supplies most eager gain; projection alone
  adds little full-request benefit. Length-aware batching 1.40x faster than
  compiled native FIFO on a diverse trace but worse p95 arrival latency. Decider
  and Clef audits: 3,024 decisions each, all 1,112 returned choices preserved,
  but Clef changes scores, probabilities and serving confidence thresholds.
- **Adopt**: audit-before-replay rule (5.1); measure p95 and irregular arrivals;
  graph replay only behind an answer-level test.
- Caveat: hardware/version-specific.

## D. Limits, semantics, safety

### D1. What Can't Jev Decide? Probing the Limits of One-Pass Decision Models
arXiv:2610.24929 · Yang et al. · abstract.

- One-pass decision models find/select records without error up to 20k tokens and
  64 options; accuracies fall to 53-80% at 16 updates of one user (similar records
  interfere); model follows a stale summary of state; answers 97.5% of items a
  reference LLM solves in one forward pass, but only 74% of the rest; confidence
  flags its own errors but not errors inherited from stale input; explicit or
  trained handoff options did not catch the stale-input errors. Open replicas
  share these limits.
- **Adopt**: scope limits (5.7, 9); pair with state verification/retrieval/System 2;
  do not promise reasoning over multi-update state; evaluations must include
  stale-state arms.

### D2. When Multiple Choices Are Correct: Asymmetric Probability Allocation in Jev and Other Decision Models
arXiv:2610.29217 · Munot · abstract.

- Jev, Liquid d1, GPT-6 Luna Decisions on MetaTool, HotpotQA, ECtHR: probability
  thresholds select at least one correct option in >= 98% of lists, but exact-set
  accuracy is only 39-65%; lowest-ranked valid option gets 55-72 points less
  probability than the highest; five identical copies of a correct option show
  17-79 point mean max-min gaps. On ChaosNLI, when two labels' annotator vote
  shares differ by < 10 points, model probabilities differ by 67 points on
  average.
- **Adopt**: non-goal for v0.1 (1.2); never promise multi-select via thresholds;
  add duplicate/multi-correct diagnostics to eval (6) if used for lists.

### D3. Claim Laundering: When Agent Decision Models Trust Records Over Reality (EVIGATE)
arXiv:2610.25947 · Khezresmaeilzadeh et al. · abstract.

- Paired states vary observation, logged action and explicit success claim in
  Android traces, ALFWorld, WebShop (12 configurations). Records dominate
  commitment decisions; after claimed-but-failed steps models still stop,
  advance or purchase in 53-100% of cases. Linear probes on intermediate hidden
  states distinguish success from failure steps (AUROC 0.77-1.00); activation
  patching shows record influence grows in later layers. EVIGATE intermediate
  layer veto needs no extra forward pass (0.04-2.0% latency); +18.7 points live
  ALFWorld, +5.0 WebShop, +5.1 phone simulator. Gates calibrated on offline
  counterfactuals do not transfer to live trajectories.
- **Adopt**: hidden-state veto pattern as research track (5.7); treat agent
  records as untrusted evidence; evaluation with conflicting record/observation;
  recalibrate any gate on live traffic.

### D4. Learning to Formalize: Bridging Open-Ended Workloads and Fast Decision Models
arXiv:2610.36595 · Pei et al. · abstract.

- Small candidate formalizer trained on offline teacher-generated lists constructs
  explicit validated alternatives from task context; a frozen decision model
  then selects. CALVIN-D: 11% success with generic motions vs 46.5% with DeepSeek
  V4 Flash pose candidates (Jev 1.13.0, 200 episodes); six-arm test: at most 52.6%
  task success with the fine-tuned formalizer vs 11.8% without; end-to-end 2.09 s
  vs 3.67 s Qwen3.5-27B.
- **Adopt**: formalizer as a separate component (5.7): decision model does not
  invent its own options.

### D5. Confidence Is Not a Promise: A Reference Audit of Typed Decision Models
arXiv:2610.36311 · Brom · abstract.

- Laya (5 checkpoints) vs Jev 1.13 across 190 exchangeable evaluations: a
  point-estimate threshold breaks a promised accuracy bound in 147; LTT keeps it
  in all; Beta lower-bound decides more items on average in 128, fewer in none,
  without its guarantee. Jev calibrated in English keeps a 95% promise in 8 of 51
  locales. Typing noise breaks a promise calibrated on clean text; noise
  augmentation raises noisy accuracy with no clean loss (exploratory). Fine-tuned
  Laya needs 250-8,000 labels to match Jev and does not on LIAR2. Under drift the
  preregistered Bayesian retraining claim fails; re-qualifying thresholds each
  window keeps the promise more often. On M3 neither decider beats a constant.
  Confidence separates right/wrong with AUROC 0.80-0.96 but does not select
  faithful explanations.
- **Adopt**: per-locale/noise/drift evaluation, re-qualify thresholds per window,
  LTT, never present a confidence as a per-item guarantee (3, 6).

## E. Benchmarks and evaluation

### E1. TypedBench: A Benchmark for Calibration, Framing Sensitivity, and Cost in System One Decision Models
arXiv:2610.11392 · Sharma et al. · read: design, metrics, suites.

- Seven policy-led programmatic generators (support tickets, phishing email, RAG
  relevance, log triage, policy compliance, guardrail intent, multilingual
  tickets) and nine suites A-I: calibration, wording robustness, scale (K 2-255,
  state 128-30k tokens), robustness (distractors, 5% label noise, typos 2-5%,
  Cyrillic homoglyphs, none-correct, prior shift), co-asked question
  interference, ordinality, yes/no coherence, routing, cost value.
- Metrics: ECE (15 bins), **ECE / null ECE** (ratio to expected ECE of a
  perfectly calibrated model with the same confidences), smooth calibration
  error, Brier with Murphy decomposition, NLL floor 1e-4, risk-coverage/AURC/
  coverage at <= 5% risk, exact/off-by-one, MAE, QWK, RPS, monotonicity,
  Spearman across rubric sizes, realised cost per 10^4 decisions under cost
  matrix vs Bayes policy, latency.
- Reported findings: hosted model follows policy but is wording-sensitive and
  systematically underconfident; under asymmetric costs using its probabilities
  can be worse than top-answer; decoders route exactly but slow as options/
  questions grow; encoder is least accurate on policy questions and degrades
  with more options.
- **Adopt**: entire suite/metric taxonomy as the evaluation blueprint (6);
  generator-first approach, control arms, audits, hash-verified data.

### E2. Evaluating and Benchmarking the System One Model Jev
arXiv:2609.37647 · Deußer et al. · abstract.

- Jev 1.13.0 zero-shot on 37 datasets (346,009 requests, < $10) vs Qwen3.8-27B
  and Gemma-4-E4B scored via option probabilities: Jev beats Qwen on 27/37,
  Gemma on all 37; 95-99% on IMDB, SST-2, HellaSwag, ARC. All degrade on
  low-resource languages, fine-grained/noisy labels, rubric judgments; binary
  thresholds need tuning (UNFAIR-ToS micro-F1 0.50 -> 0.75 with thresholds);
  probes rule out shallow memorization but not memorized QA pairs.
- Sequential decisions: 35% ALFWorld unseen tasks, 42% TextWorld (90 games),
  21% BabyAI-Text, optimal blackjack 90%, often repeats no-effect actions;
  Qwen completes more ALFWorld/TextWorld (54.5%, 51.1%) but shares failures.
- **Adopt**: re-benchmark baselines on these suites; note that threshold tuning
  and sequential failure patterns are expected; include low-resource/noisy-label
  slices.

### E3. System One Decision Models: A Survey
Rafe & Das, preprint 29 Oct 2026 · read: abstract, at-a-glance, figures.

- 379 original open implementations (dated census), 248 graded studies, 3,519
  extracted values; five research lines converge on the typed contract.
- Three regularities: (R1) contract travels, robustness to option names belongs
  to each checkpoint; (R2) calibration belongs to model + task together, audit per
  schema; (R3) escalation saves money only when confidence ranks errors AND the
  price gap to the stronger model is wide.
- **Adopt**: audit-per-schema rule; don't assume robustness carries between
  checkpoints; escalation only with measured ranking quality + wide price gap.
- Caveat: fast-moving census; verify current numbers.

## F. Non-paper references (opened as web pages)

- **OpenJev / wev** (github.com/alanhuangyoo/OpenJev; Zenodo 10.5281/zenodo.22941164):
  Qwen3 backbone with vocabulary head removed, LoRA merged, pointer head scores
  options against question, questions isolated; interface distillation from live
  agent requests with LLM-judge filtering (36% of DONE claims rejected). OpenJev-4B
  ECE 0.013, 73.1% step success (153 live tasks 39-41/153), 10-40 ms general
  decision / 184 ms browser step on RTX 5090; 1.7B 10 ms / 91 ms; limitations:
  English, rare operations, premature DONE unless thresholded.
- **Kev** (github.com/jaredpalmer/kev): Qwen3.5/3.8 base; LoRA + pointer head;
  0.8/4/9/27B; rank-16 LoRA + pointer head on Qwen3.5-4B (32 layers: 24 Gated
  DeltaNet + 8 full attention, width 2560, third-party summary); fitted temperature
  per checkpoint (1.32-2.41); validated context 8,192 (27B 65,536); Decision Index
  held-out 23.3/38.0/41.0/52.3 vs Jev 54.0; Brier new sources 0.481/0.269/0.289/
  0.225 vs Jev 0.211; 10.9k stars.
- **Jev's Architecture Unmasked** (archerhume.com, 10k API probes): shared-state
  prefill, isolated question branches, direct probability readouts; speculative
  reconstruction, not measurements.
- **Cloudflare Clef** (blog, docs, NVIDIA NeMo doc): Qwen3.8-27B + joint schema
  head (small transformer routing state evidence to each question -> one logit
  per allowed option); 64k context; multimodal; Apache-2.0; Clef-flash 9B;
  Clef-2 57B on Qwen4-35B-A3B; median ~38.8 ms self-reported for flash. Claims
  leadership on Decision Index; independent comparisons mixed.
- **Liquid AI d1** (blog): d1-3B on LFM2.5-VL-3B, d1-omni-600M on LFM2.5-Encoder-350M;
  8 ms RTX 4090, 16 ms Jetson AGX Thor, 26 ms Orin, 30 ms M5 Pro; Decision
  Index 48.57; LFM Open License (not Apache/OSI).
- **JevBench** (benchmarkheaven.com/jev-models + methodology v1.8.41): 399
  systems, 334 Jev-class; Capability = mean(Intelligence, Calibration); Composite
  = weighted harmonic mean of Intelligence, Calibration, Speed, Cost with
  penalties; cost $/1000 decisions; p50/p95 latency; self-hosted estimate
  `2*p50 + 150 ms`; Jev-class caps 2x cost and 2x latency vs Jev 1.5 reference.
  Top open decoders: Starlord-27B-v2.4, Strands Decider v2 31B, Torchcast
  Decision 31B v1.0 within noise of Jev 1.16.0.
- **JevBench coherence tests** (jevbench.github.io): 50 metamorphic relations,
  12,000 frozen tests, 12 domains; 5 dimensions REP, BAT, MEA, LOG, CHO; pass
  within 0.05 probability units; 21 openly released models. Leader: Open-Jev-9B
  83.9 overall; most models score 100 on BAT but ~50 on MEA (probability measure)
  and 65-100 on CHO; Laya 56.5-63.9. Shows a decision model can be accurate and
  incoherent; measure separately.
- **Sys1Cal-v1** (github.com/little-g-ai/Sys1Cal-v1): procedurally constructed
  items with exact gold distributions, rendered in equivalent forms (direct,
  counts, scaled counts, ratio, table, nested JSON, prose, distractor); metrics:
  probability recovery, pointwise fidelity (TV), representation sensitivity,
  cross-primitive consistency (Noul/Choice/Score). Use as structural test
  generator (6).
- **Survey/genealogy details** left as background only.

## G. Second pass: coverage of the rest of the ledger (17 Dec 2026)

The survey ledger (`pozapas.github.io/system-one-models-survey`) has 248 entries:
240 arXiv papers and 8 non-paper pages. All 248 titles were screened; abstracts
of all 240 arXiv entries were fetched from arXiv. Full abstracts were read for
24 first-pass ledger papers + 107 second-pass candidates + 18 more from the
last batch (~149); the other ~90 abstracts were scanned for method keywords only
(they are almost entirely application/evaluation papers, summarised in H8).
Methods were additionally read in full for LAVOIR, PACT, Labels Override, SanSi
and parts of UniJev. Numbers below are the authors' own; none was replicated.
Tags used in ARCHITECTURE.md are in the entry headings.

## H. Second pass: what was found

### H1. New architecture and method finds (adopted or noted in ARCHITECTURE)

- **LAVOIR** (2609.30706, read method). Adds an optional `missing information:`
  slot block: one `[MASK]` per question the model could ask, placed next to the
  option markers; a 0.27M VOI head reads slot marker + decision features (top
  prob, top-2 margin, normalised entropy, m/255) and predicts the expected gain
  in the gold option's probability if that slot were answered. Capped by
  `Gini(p) * sigmoid(h)` so a confident model predicts small value; targets are
  `p_k(y*) - p_0(y*)` from a frozen snapshot with simulated answers, MSE loss.
  ABCD real conversations: +8.3 points where it asked vs -0.3 where it did not
  after the cap; 31 ms median; above Laya on 7 of 12 benchmarks. **Adopt**:
  optional ask-when-missing head, architecture 5.8. Caveats: needs simulated
  answers; zero-shot schemas are weak (0.51-0.52 accuracy).
- **PACT** (2609.35865, read method). Canonical choice space (scatter code
  logits to canonical option indices); difference-in-differences margin over
  counterfactual pairs that differ in one answer-flipping fact (`softplus(m-d)`,
  m=2 nats; offset-invariant); JSD permutation consistency between two
  renderings; evidence-necessity regulariser on the ablated context where the
  decisive fact is deleted; earth-mover/CDF-squared loss for ordinal fields;
  contextual temperature `T(x) = softplus(a + b ln C + c ln(L/1000))`; weights
  (0.5, 0.5, 0.2, 0.3). Accuracy flat (84.6% vs 85.2%), position flips 9.8% vs
  13.8%, ordinal MAE 0.232 vs 0.311, NLL -26%. **Adopt**: optional regularisers
  and contextual-T alternative (2.7, 3, ablations 14-15).
- **LabelsOverride** — *Labels Override Definitions in Jev-Style Typed Decision
  Models* (2610.02586, read methods/mitigations). Rendering `{label}:
  {definition}` makes open checkpoints follow the label; definition-only
  rendering (von) is exactly label-invariant and deleting all definitions left
  Laya's accuracy nearly unchanged (0.8559 vs 0.8487) even though definitions
  alone support 0.7971 on PolicyBench. Two-call test distinguishes the regimes. Mitigations: M1 arbitrary labels + rule in definition = +0.1511 on
  PolicyBench-XF but costs accuracy on ordinary classification; M2 null-state
  prior correction `p~(o_i|s) ∝ p(o_i|s)/p(o_i|∅)^alpha`, alpha=1, cached
  empty-state call, helps label-biased checkpoints +0.039 to +0.075, hurts the
  definition-only von by 0.352; M3 instruction to ignore labels only +0.0138;
  M4 two-rendering disagreement flag: accuracy on unflagged 0.742 -> 0.892 at
  81% coverage, precision 0.898. Confidence inverses under contradicting labels.
  **Adopt**: definition-only blocks + label metadata (2.2), label-bias checks
  (3 #5), ablation 13.
- **SanSi** (2610.07730, read method). Ouro-1.4B looped backbone; readout after
  every loop = frozen LM-head letter rows `W` plus per-loop rank-16 correction
  `U_t V_t` and temperature `tau_t`; every loop trained with CE + Brier;
  rank-64 LoRA shared across loops; 8 loops; 72.0% on 10,027 decisions (+13.5
  over non-looped same shape, +5.3 over newer non-looped, -1.8 vs 3x larger);
  loops extend solvable depth beyond training depth; used as verifier for RL.
  **Adopt**: supports LEV-style looped track (5.6).
- **UniJev / CORA** (2610.25784, read sections). SFT improves accuracy in text,
  image, video; RLCD variants change accuracy little and calibration
  inconsistently; CORA (Confidence-Outcome Reliability Alignment) groups
  predictions by confidence bin and optimises each confidence toward the
  empirical accuracy of its bin. Lowers image/video ECE at 2B and 9B, no RL.
  **Adopt**: optional per-modality post-hoc calibration (3 #9).
- **Verdict** — *Encode Once, Decide Many* (2610.20778). Verdict-MQ 395M encoder
  with a structured mask making state encoding independent of questions,
  questions isolated from each other, option order irrelevant by construction;
  KL 0.080 vs fine-tuned Laya 0.117 and Brier 0.045 vs 0.061 on typed-decisions
  (matches soft gold better; accuracy margin past saturation); question-aware
  copy of state gains 0.9-3.5 points on RACE/MultiRC at 1.4-2.5x latency and
  nothing on typed decisions; coverage term pins the score level only weakly and
  the abstention threshold drifts, so a quantile threshold aligns operating
  points. **Adopt**: quantile abstain threshold (3 #8); independent encoder
  evidence.
- **MetaEncoder** (2610.11316). Bi-encoder vs cross-encoder vs constrained
  decoder across scales: cross-encoder most accurate; bi-encoder latency stays
  near-constant as the candidate pool grows (offline candidate embeddings) while
  cross-encoder/constrained-decoder cost scales with the pool; for closed-set
  tasks keeping candidates in the request matters for bi-encoders; contrastive
  Muse-Glimmer bi-encoder reaches open-set retrieval. **Adopt**: bank-mode
  trade-off evidence (5.2).
- **SeeingOptions** — *Seeing the Options: What Should a Visual Candidate See?*
  (2610.33702). For visual candidates, forking each candidate from a cached
  encoded request (candidate sees request, never other candidates) recovers
  11-13 of the 12-17 points lost by independent encoding at the price of
  per-request reuse; order invariance exact whenever candidates never see each
  other; candidate-to-candidate interaction adds nothing (and a joint encoder
  retrained isolated lost 0.3-1.1 points). **Adopt**: forked-request bank mode
  (5.2).
- **JevCascade** (2610.07716). Menu-only interventions predicted from the cached
  first-pass distribution within 4.2 points; uniform extra passes buy
  calibration but almost no accuracy; confidence cascade beats re-asking at
  matched cost; curated 5-candidate menu lets 0.8B reach 95.4% on CLINC150 vs
  80.0% for 4B on all 150 labels. **Adopt**: menu curation, cascade (5.1, 5.3,
  ablation 16).
- **SystemSwitch** — *System Switch* (2610.09683). Accuracy, calibration and
  confidence sensitivity (AUROC) are distinct; similar-accuracy models differ
  widely in AUROC; deferring the least confident 30% to a reasoner gains in
  proportion to actor AUROC (rank corr 0.87); closed-loop gains were modest.
  **Adopt**: report confidence AUROC; gate cascades at equal latency (5.3, 6).
- **LLM-as-Jev** (2610.02076): off-the-shelf Qwen3.5-4B/0.6B already work as
  decision models; KL-divergence anchors prevent degradation of general text
  generation during fine-tuning; "Thinking Jev" spends budgeted reasoning on
  hard items. **Adopt**: KL anchors for any decoder fine-tune; baseline.
- **GeneralDecision / JEVal** (2610.03935): 11,257 instances, 36 datasets, 10
  domains; decision models weaken on specialist knowledge and faithful
  uncertainty, often overstate probability; in long-horizon agent tasks local
  errors accumulate; SII-Decision distills a model's own reasoning into a
  single-pass first-token 27B near Jev at ~0.1 s. **Adopt**: evaluation scope.
- **AnyJev** (2610.00831): training-free letter-readout corrections: divide out
  label prior estimated on unlabelled inputs; average log-probs over K cyclic
  rotations (flip rate 0.33 -> 0.14/0.18; stopping rule reads 7-10 rotations of
  18; 2.2x decisions/s). **Adopt**: baseline when no mask isolation; our mask
  removes the need.
- **Permutation-Robust Decision Modeling with Candidate-Independent Block-Causal
  Attention** (2610.01601): decoder-side candidate isolation + position reset
  lowers permutation sensitivity across Gemma 3 1B, Qwen3 1.7B/4B; isolation is
  the primary effect. **Adopt**: confirms isolation mechanism.
- **BiomedEnc** — *From Retrieval to Typed Decisions* (2610.02486):
  retrieval-trained sentence encoders help only some heads (primitive residual
  head 10 of 15 comparisons, cross-head 1 of 15, hurts 5); cross-head > prior
  head; cross-entropy beats policy-gradient recipe by 2.5-3.0 points because
  reward normalisation inflates the score-function term 3.6-15x; an unbiased
  leave-one-out estimator recovers most. **Adopt**: no-RL stance (2.7).
- **Ufakzeka** — *ufakzeka-karar* (2610.06744): 182M Turkish model; options
  scored blind at shared positions (sequential head shuffled-answer flip
  2.3-2.8%); REINFORCE lost 10.2 macro-F1 to CE; dev-fitted temperature
  increased held-out ECE 0.027 -> 0.045; expected-error "not sure" signal.
  **Adopt**: no-RL, isolation, calibration-transfer evidence.
- **NumericJev** (2609.28587): training-free multiway decision tree for numeric
  output; 100-value grid in 2 rounds; range-normalised MAE 1.84% vs 5.18% direct
  choice. **Adopt**: optional numeric readout (5.8).
- **Bongard** (2609.39111): T5Gemma 4B-4B encoder-decoder separates reading
  state from judgments, branches share encoding; 7.09B trainable; 78.05% on
  DecisionBench (23,900 decisions); 36 ms short / 221 ms for 32 questions;
  joint-embedding post-training 75.7 -> 85.9% on rephrasings. **Adopt**:
  alternative backbone family (5.8).
- **Dyad** (2609.36116): environment-conditioned action encoder embeds candidate
  actions in parallel and scores them against the LLM's evolving state; frozen
  LLM + trained encoder helps on unseen environments; joint training beats RL
  post-training (+3.80 avg ALFWorld at 9B). **Adopt**: agent/RL design cousin
  (5.8).
- **ASOM** — Audio System One Model (2610.22401): frozen speech + text encoders
  + 6.2M reader; 20 questions in 13.1 ms; matches a classifier on the same
  features; beats best zero-shot ALM by 0.072; 21 unseen corpora, 13 languages.
  **Adopt**: audio extension reference (5.8).
- **ProbSensing** — *Probabilistic Sensing, Deterministic Authority* (2610.10978):
  model output admitted only as an observation record `{true, false, unknown}`
  with a score (unknown denies), thresholds fitted at a declared false-positive
  ceiling; deterministic sufficiency-checked contract makes the decision;
  union-bound error budget over sensed fields; 13 flips in 21,000 test verdicts,
  each under its registered bound. **Adopt**: safety pattern (5.8, 1.2).
- **SearchJev** (2610.05107): 5.2-5.3x faster than same-size autoregressive
  models, ECE -41-74%; SLCD soft-label learning for calibrated decisions.
  **Adopt**: soft-label calibration reference.
- **Jev-Guard** (2610.18326): policy-tree routing + safety classification;
  93.72% safety accuracy, 58 ms, 93.10% hierarchical routing accuracy; cuts
  mean review time 4.80 s -> 1.33 s in a harness. **Adopt**: hierarchical policy
  routing candidate (v0.2).
- **SharedKV-BT** (2610.07327): node-local typed decisions for behavior trees,
  stage-local candidates, shared KV; 2.36-4.15x faster than prompt-matched
  autoregressive decoding; joint accuracy 75% -> 94% on manipulation.
  **Adopt**: stage-local candidate restriction in agent tracks.
- **FastJEV** (2610.11379): shared context anchoring + candidate prefix sharing
  for multimodal inference; depth pruning 43.75-45.83% retains 93.66-97.52% of
  scores; prefix sharing can raise latency - sharing granularity and schedules
  must be designed together. **Adopt**: systems note.
- **Chinese Decision** (2610.23170): units letter logits + span head on one
  merged LoRA for Qwen3.5 0.8/2/4B; 13.05M decisions; retaining decision ability
  costs 5.0-10.7 F1 on extraction. **Adopt**: multi-head sharing reference.
- **RSAJEV** (2610.15742): training-free abstention prototype memory: cache K
  slot representations per class as prototypes, nearest-neighbour/shrinkage
  readout; open-set AUROC 0.91-0.99 vs symbolic confidence 0.38-0.96.
  **Adopt**: research direction for abstention with prototypes.
- **Jev-Mem** (2609.23986) and **Mnemon** (2609.36059): decision models as fast
  memory controllers/retrievers in dual-system agents (Mnemon 91.7% LoCoMo,
  83.8% LongMemEval-S with a small answering model; Jev-mem 0.777, 0.93 s per
  query). **Adopt**: application architecture; not core.
- **CalOn** (2610.17113): 0.6B encoder jointly encodes text + type definitions
  and considers the requested types together for entity/relation/event
  extraction. **Adopt**: extraction extension.

### H2. Data, calibration, statistics, evaluation findings that change tests

- **HostedIIA** — *Does a Hosted Decision Model Respect Irrelevant
  Alternatives?* (2610.16655): 299,463 calls; every added option moved gold-vs-
  strongest-wrong log-odds by 0.20-0.52 nats RMS (1.2-3x run-to-run variation;
  ~1 nat at 255 options), even when the added option took <=0.1% mass; shifts
  directional with similar/paraphrase options; independent yes/no scoring
  removed dependence but picked the right answer 8.7 points less often.
  **Adopt**: R4 trade-off, ablation 17.
- **OrdinalBias** — *More Choices, Fewer Decisions* (2609.38827): 40 datasets, 9
  models; models underuse ordinal scales (final decisions concentrate on fewer
  labels than gold), strongest on ordinal tasks, worse with finer scales,
  survives shuffling; mitigable by targeted training. **Adopt**: ordinal eval
  metrics (6); ordinal transport loss (2.7).
- **ArithmeticReject** — *When the Right Answer Is Missing* (2609.39496):
  answer-present 99% but correct rejection only 7% despite an explicit reject
  option; Boolean verification 99%; dev threshold raises rejection to 79% while
  keeping 97%. **Adopt**: coverage/answer-absent gates (3 #12, 6).
- **Fallback** — *Lost in the Fallback* (2610.19856): correct recognition did
  not transfer to correct fallback use; logically equivalent fallback rules
  disagreed. **Adopt**: fallback eval (6); do not use fallback options as the
  abstention mechanism (3 #11).
- **CoverageReject** — *Benchmarking candidate coverage and rejection policy
  transfer* (2610.03387): Jev policy calibrated on DBpedia rejected 69.3% of
  covered Emotion inputs; source calibration did not preserve target operating
  points. **Adopt**: per-domain threshold recalibration (3, 6).
- **PrevalenceShift** (2610.26325): decision fine-tuning was not uniformly
  better than backbones; hosted Jev calibration under shift grew more than a
  fine-tuned DeBERTa only on financial sentiment; label-free EM correction helps
  but labelled recalibration helps more; DeBERTa needed 100-250 labels to
  overtake Jev on hate speech; Qwen3.5-4B QLoRA overtook Jev with <=2,500 labels
  on every dataset. **Adopt**: risks + data scale.
- **Tabular** — *Typed Decision Models on Tabular Data* (2610.19536): decision
  models match LLMs cheaper; three more robust to question rewrites; **no model**
  robust to table organisation (>= 1/3 of decisions change under some rewrite).
  **Adopt**: structured-state rewrite eval (6).
- **DecisionPivot** (2610.28522): contrast pairs reveal ranking vs correctness
  gap (Perplexity Decider 92.3% pairwise ranking vs 74.1% both-correct); 27B
  models 2.6 points apart overall had 70.1% vs 44.2% contrast-group accuracy.
  **Adopt**: contrast pairs in eval (6).
- **NamePolarity** — *Type-Safe Is Not Error-Free* (2609.26758): option-name
  polarity; `yes/no` names produced up to 70.4 pp more decision flips than 0/1
  controls under name-definition reassignment; AUC 93.8% -> 23.2%. **Adopt**:
  option rendering rules and label tests (2.2, 6).
- **TwoUncertainties** (2610.33258): audit of 142,658 comments; confidence
  conflates human disagreement (contested labels) with decision risk; decomposed
  parallel sub-questions recover a disagreement signal only for weaker models.
  **Adopt**: 3 #10; contested-label eval.
- **JevAgentHarness** (2610.21412): AgentDecisionBench; isolated-question
  accuracy overpredicted agent control; without a fitted confidence threshold,
  delegating tool choices lowered agent success by 19 points. **Adopt**:
  thresholds fitted on dev; evaluation in loop; ablation 16.
- **JevOut** (2609.30243): probability-guided natural context additions
  redirected 61.4-73.2% of initially correct decisions in four systems incl.
  Jev; 91.6% of 250 samples judged natural by 3 annotators. **Adopt**:
  robustness suite (6); risk.
- **ReadingWrong** — *Reading Right, Acting Wrong* (2610.18579): most wrong
  actions follow correct reading; errors combine facts wrongly; code-composed
  answers repair failures; missing next sub-goal. **Adopt**: composition in code.
- **Decision Model Factory** (2610.34956): recipe for specialist models; a
  runner that computes only permitted-answer probabilities and reuses shared
  context more than doubles serving speed with unchanged decisions.
  **Adopt**: serving note.
- **Sys1Cal paper** (2609.35342): Jev Choice presents P(A) and P(not A) as if
  summing to 1 while missing a third truth value P(U) ("I don't know");
  recovering P(U) improves median soft accuracy 0.771 -> 0.978. **Adopt**:
  supports coverage/nulls (3); Sys1Cal tests in 6.
- **ProbabilityBench** (2610.17016): exact instance-level ground-truth
  probabilities in three simulated memo domains (KL measurable); most
  cost-quality Pareto-frontier models are decision models; meta-evaluates
  calibration metrics. **Adopt**: evaluation reference.
- **ProbabilityContracts** (2609.37470): equivalent probability requests via
  Event vs Choice interfaces changed the binary action on 32.8% of valid pairs
  at defer cost 0.10; disagreement certified only 11-52% of pair error.
  **Adopt**: interface coherence / cross-primitive consistency (6).
- **BeyondCalibration** (2609.33209): Jev's `P(X)` and `P(not X)` miss summing
  to 1 by 0.064 on average (Qwen 0.293 first-token; 0.122 verbalized); three
  single-label probabilities sum to 1.14; violations ~5x repeat noise and
  concentrate where uncertain. **Adopt**: coherence tests (6).
- **MoreFeatures** (2609.36154): more raw numeric features hurt HAR zero-shot;
  semantic rendering helps; interface is part of the model. **Adopt**:
  serialization matters; `facts` module design caution.
- **JevForest** (2610.10615): feature acquisition ordering task-dependent;
  asking all questions in one batch beat sequential forest queries at lower
  cost. **Adopt**: batch questions; prefer asking in parallel (R1).
- **MultiTeacher** — *From Probabilities to Decisions: Search and Multi-Teacher
  Distillation* (2610.09188): averaging Jev + Qwen labels beat Qwen-only budget
  by 9.6 Elo in chess evaluation; in reranking Jev labels alone matched Qwen's;
  distilling pairwise judgments into a compact evaluator makes search fast.
  **Adopt**: teacher mixes (4), 5.8.
- **Decision-Native Recommendation (DICE)** (2610.34124): next-item distribution
  over supplied candidates from LLM representations; candidate-order
  consistency and calibrated confidence; demonstrates interface on recommendation.
  **Adopt**: reference.
- **Graph anomaly** (2610.30777): Jev-GAD training-free generalist detection;
  percentile evidence fed as typed questions. **Adopt**: application reference.
- **KITE** (2609.27535): typed behavioral kernel evaluated once per unique state;
  sparse flagship anchors; state-sampling reduces cost. **Adopt**: efficient
  population evaluation idea.

### H3. Safety, injection, privacy, bias (mostly adds tests and warnings)

- **OptionChannel** — *One Word Opens the Gate* (2610.12292): seven open models
  scored 36-72% on allow/block guardrail tasks; six lines of server log text
  raised fail-open 0% -> 63% on an otherwise correct policy; a misleading
  permissive option name raised fail-open to 93-100% where labels were in the
  input; every defense tested was defeated by some attack; confidence did not
  flag reversed decisions; deterministic rules over parsed policy fields reached
  100%. **Adopt**: 1.2 non-goal, risks, label rendering.
- **Decision Hijacking** (2609.28613): prompt injection shifts action
  probabilities but rarely switches to attacker target (1.8% -> 3.5% with
  adaptive attacks); contextual-relatedness claims small effects; override
  markers reduce influence. **Adopt**: injection eval.
- **Nudge the Judge** (2610.18612): Jev Program Decision Hijacking in 228 real
  applications; 81.5% exhibited flips, 98.6% of those led to downstream effects.
  **Adopt**: evaluate whole application pipeline, not just model.
- **DICE** (2610.14404): adapter-boundary attacks (state extraction, question
  generation, output interpretation) can alter decisions while model responses
  stay authentic. **Adopt**: check adapter boundaries in systems.
- **Hidden Risks** (2610.04985): security, privacy, dual-use of Jev and NanoJev;
  prompt injection/suffix attacks; supply-chain risks. **Adopt**: risk register.
- **TupleBench** (2610.23668): full outputs leak sensitive cause 62.85-75.35%
  recovery even when cause is excluded from candidates (selected label alone
  51.04-57.64%); confidence fields add leakage; workflow-constrained privacy
  quantization (WCPQ) proposed. **Adopt**: 5.1 privacy note; output surface.
- **Same Attack, Different Judge** (2609.17820): Jev most robust on input
  moderation but forgery bypasses 19-29% of flagged phishing emails. **Adopt**:
  adversarial eval.
- **JevAdvBench** (2609.31142): black-box attacks on Jev/open models; identical
  clean re-runs can differ. **Adopt**: attack suite.
- **DecisionRobust** (2610.19118): text and vision robustness benchmark; label
  consistency checks reduce attack success; transfer varies. **Adopt**: eval.
- **TUPLE-Bench / Privacy** — covered above.
- **Calibrated to Whom?** (2609.36399): persona/language effects on cultural
  value answers; Arabic confidence lower; language-of-item effects. **Adopt**:
  per-locale audit.
- **NoPromise / Confidence**: covered in D5.

### H4. Multimodal and domain-specific architecture references

- **Visual Jev** (2609.25845): shared visual prefix, LM-head candidate readout,
  independent question branches; 4B + task SFT 83.4 -> 88.5 macro accuracy;
  shared-prefix inference 20.5 -> 5.6 ms per question at 32 questions (3.7x);
  option reordering changed 17% of accept/review decisions on SNLI-VE.
  **Adopt**: shared-prefix vision support; order tests on vision.
- **From Text Decisions to Pixels** (2609.29283): PixelJev 2B LoRA / frozen 4B;
  64-shot adaptation Pets 60.13 -> 92.40%; specialist DINOv2 probes stronger on
  source recognition; accuracy gains do not ensure calibrated probabilities.
  **Adopt**: adaptation recipe reference.
- **VideoJev** (2610.18615): shared head scores temporal intervals and textual
  options against video; cached inference per query and joint inference for
  multiple queries in one pass. **Adopt**: video extension reference.
- **Qwen-Audio-Jev** (2610.21614): audio LALM + Jev decision head; Choice 79.23%
  MMAU, Noul 94.20% VoxCeleb1-O; streaming Tiny variant. **Adopt**: audio
  reference.
- **PathJev** (2610.32478): MedGemma-1.5-4B + LoRA + decision head on
  histopathology; organ-specific candidate sets + none-of-these; 40k patch
  states; beats generative same-backbone. **Adopt**: domain pattern.
- **OmniMed-Jev** (2610.00381): candidate-conditioned multimodal decisions lower
  calibration error up to 10x vs generative baseline on same backbone/data;
  counting still worse. **Adopt**: evidence for decision-native calibration.
- **MJev-Spatial** (2610.22276): scores candidates with the VLM's pretrained
  query/key projections, no new parameters; choice/score/2D point via
  coarse-to-fine bins. **Adopt**: zero-parameter readout reference.
- **UniJev** covered in H1.
- **RetiJev** (2610.30947), **DKnown-Jev** (2610.24358), **MedJev** (2610.36006),
  **RubriX** (2610.34875), **TimesJev** (2610.26002), **AGRI-JEV** etc. are
  domain fine-tunes; no new core mechanism beyond those above.

### H5. Benchmarks and tooling

- **TypedBench**, **Sys1Cal**, **JevBench**, **Coherence** — first pass.
- **ProbabilityBench** (2610.17016), **DecisionPivot** (2610.28522),
  **DecisionRobust** (2610.19118), **GeneralDecision/JEVal** (2610.03935),
  **Choice2Seq** (2610.16191; sequential retention of correct choices: Jev
  97.1% selection accuracy but only 33.0% retained in arithmetic construction).
  **Adopt**: add sequential-construction retention test only if builder is in
  scope; otherwise note as out of scope.

### H6. Papers that only confirm first-pass conclusions (no change)

- **Verdict/PRISM/Releasing Inner Jev/LLM-as-Jev**: encoders + masks + proper
  scoring remain viable; head-only training usually loses to LoRA on decoders;
  instruction-tuning matters.
- **UniJev/CORA, SearchJev, Slcd, KITE**: calibration methods to test later.
- **JevVibe, SecJev, Jarvis, Laya-as-assessor, COGNIT-Guard, 5G/edge papers**:
  application papers showing deployment; no core changes.

### H7. Security/monitoring checklist distilled from the second pass

1. Render option definitions without semantic labels; test with neutral labels;
   never rely on `yes/no` polarity for semantic switches.
2. Never let a decision model be the final authority for allow/block security
   decisions; parse policy fields deterministically and keep a symbolic check.
3. Test natural-context redirection and log-text injection, not only prompt
   injection; test the whole adapter pipeline (state extraction -> question
   generation -> interpretation).
4. Treat record/observation conflicts as a separate safety arm; use EVIGATE-like
   hidden-state or trust-mode mechanisms only after live calibration.
5. Quantize or restrict output probabilities for untrusted recipients.
6. Monitor label prior shift (chi-square on predicted labels) and re-qualify
   thresholds per window; monitor confidence AUROC as well as accuracy.
7. Test fallback options, answer-absent items, table/state rewrites, ordinal
   scale utilization, and contrast pairs before promoting any checkpoint.

### H8. Not read in full (title/abstract scan only)

About 90 of the 240 ledger arXiv entries were not read beyond a keyword scan of
their abstracts. They are overwhelmingly application or evaluation papers
(domains: medicine, law, education, political science, networking/5G, robotics,
finance, e-commerce, recommender systems, materials, etc.), plus domain
fine-tunes (SecJev, HydroJEV, Jev-IDS, AgriJev, Jev-Mobile, RoboJev, Jev-GAD,
etc.). None of their titles/abstracts described a new core decision architecture
mechanism beyond those in H1-H5. The 8 non-paper ledger pages: 5 were read in the
first pass; Vercel's latency note, robbalian/rev, and TypeSafe workflow evals were
not opened.

## I. Ultra-small models (size search, 17 Dec 2026)

- **TinyDecide** (huggingface.co/TheREZOR/TinyDecide; Apache-2.0; Dec 2026
  release, earlier Oct posts). 10.4M build and 13.8M build (full 30,534-token
  vocab). Backbone ELECTRA-small (12 layers, width 256), FFN cut 1024 -> 768,
  vocab 16,000 keeping every character. 4-bit matrices and embeddings; 6.2 MB
  (10.4M) / 10 MB (13.8M). Engines in JS (reference, matches PyTorch to 3e-6),
  Python, Rust, and ESP32-S3 (8-bit activations, probabilities within ~0.02).
  One message + any number of questions; each question attends to the message
  but not to other questions; reads first 127 tokens. On an M5Stack Cardputer
  (ESP32-S3, 8 MB flash) the 4-question, 67-token quick start takes 1.1 s.
  Training: public labelled tasks with benchmark train splits excluded, ~62k
  real messages labelled by Qwen3.6-35B-A3B, programmatic checks for
  numbers/times/contacts; distilled from an ensemble of two full-size models;
  proper scoring rules with one temperature per answer type. Held-out tiers:
  82.8% known types / new messages; 82.2% new wording; 86.3% new question kinds
  (teacher agreement); 86.3% unseen public slot types; 92.4% numbers, times,
  counts, contacts; 82.0% steering attempts; 65.2% on 10 unseen public task
  families. ECE 0.02-0.15 on tiers with true labels. Decision Index self-scored
  5.77 (10.4M) / 6.31 (13.8M) against 2026-09-28 board; first among <100M
  entries if self-score accepted. Limits: English; first 127 tokens; short
  everyday messages; NLI/two-step reasoning close to chance. **Adopt**: proof
  that ~10M/6 MB on an MCU is real for a narrow envelope; 4-bit export recipe;
  question isolation at tiny scale; proper-scoring + per-type T.
- **Bekko System One v0** (HF blog "Bekko System One: building ultra-small
  decision models that run in a browser", 30 Sep 2026; github.com/hotchpotch/bekko-system-one;
  S1MB blog). 17M / 68M / 400M; all parameters vs "active" excluding lookup
  embeddings (17M: ~4M AP; 68M: 42M AP; 400M: 343M AP). Backbone: Ettin family
  (ModernBERT architecture; Ettin-reranker initialization better than
  Ettin-encoder at 68M: overall CE 0.718 vs 0.762; 17M nearly tied). Architecture:
  shared prefix (state + instruction) K/V computed once, each candidate block
  attends to prefix + itself, never other candidates; candidate-only mean
  pooling into scoring head. 17M exported as ONNX + INT8 token lookup, ~29 MB,
  runs in browser CPU. S1MB (137 benchmarks, 26,269 judgments): Task Avg 400M
  50.60, 68M 40.46, 17M 27.57 vs Jev 1.13 59.59; Borda 400M 76.21 (2nd of 23 on
  the 30 Sep snapshot, above Open-Jev-9B/27B), 68M 62.23, 17M 46.57; but
  generalisation benchmarks (synthetic, GPT-6-Astra): Jev 96.27, Bekko 400M
  54.48, 68M 32.48, 17M 18.96. Training ~2 h (17M), 5.5 h (68M), 25 h (400M) on
  one RTX 5090 on ~6.59M cases (153 subsets). Author's conclusion: data quality
  (synthetic + public) matters more than architecture; sub-100M active models
  could eventually get close on generalisation, not yet. S1MB blog: 23 models,
  Jev Borda 86.51 first, Bekko 400M second, 68M 10th, 17M 12th. Benchmark
  Almanac (17 Dec 2026): 219 entries, top superion-s1-v6-int4e-vllm-kv1 77.5,
  pplx-decider-v1.2 72.8. **Adopt**: shared-prefix attention is a cheap tiny
  architecture (aligns with our prefix-tree mask); Ettin-reranker init; active
  param reporting; in-domain vs generalisation split; realistic 17M/68M/400M
  expectations. Caveats: S1MB training domains overlap evaluation (author
  discloses 77 subset names in common).
- **GLiDE: A Fast, Calibrated Decision Model Distilled from Reasoning
  Teachers** (2611.26509, Fastino; 0.4B / 0.8B / 2B / 9B / 27B). Builds on Qwen
  hybrid: removes causal mask from the 16 full-attention layers (keeps causal
  Gated DeltaNet recurrence), dedicated 255-option-code readout initialized
  from LM-head rows, answer prefix position. Progressive training: LoRA
  reasoning teacher (64k traces), remove causal mask + soft-target distillation
  from multiple teachers (target = average of direct and post-thinking
  distributions when direct confidence < 0.8, else direct), five short rounds
  with recursive weight averaging, final diverse mixture; loss 0.3 CE + 0.7 KL.
  Each of five sizes outscores alternatives of equal or smaller size on HF
  Decision Index; 27B V1.2 rank 1 with 71.52 hidden-set score, ECE 2.0% with no
  post-hoc temperature, 92.9 ms median on one GPU. **Adopt**: reasoning
  distillation recipe for our decoder/tiny tracks; non-causal full-attention
  layers; 255-way option readout; confidence-gated soft-target blending.
- **Honest Small Decision Models for Finance: Scale, Specialization Collapse,
  and Mixed-Corpus Remediation** (2611.03755; 0.8B-32B, nine rungs, two
  families). Narrow fine-tuning cost 9-45 points of general decision
  competence; effect shrinks with scale; mixed-corpus remediation recovers it;
  on reality-labelled outcomes every rung sat at the prior (honest flat
  probabilities); best ECE at 2B (0.026) degrading at 9-32B under prior drift.
  **Adopt**: size ladder with mixed-corpus training; calibration sweet spot at
  mid-scale; don't ship narrow adapters without retaining mix.
- **Student-Guided Teacher Distillation for Efficient LLM Task Routing**
  (2610.02516). Compact ModernBERT predicts the full 60-category distribution
  and proposes top-k; a larger DeBERTa-v3 zero-shot NLI teacher reranks only
  top-k; iterate. Best student 77.5% teacher agreement; Coverage@16 91-100%.
  Warning: truncated top-k teacher scores are biased KL targets (zeroing unseen
  classes removes dark knowledge). **Adopt**: top-k teacher-efficient
  distillation for large taxonomies; don't KL-distill truncated targets.
- **Anarkali** (github.com/ToufiqQureshi/anarkali; Apache-2.0). Earlier 68M
  general typed-decision engine; now focused on web-page decisions (page_type,
  price_field, in_stock) on an Ettin-150M encoder, ONNX CPU-only release,
  abstains on unsure pages; `/v1/systemone`. No web-decision results published
  yet. **Adopt**: template for a narrow ONNX specialist.
- **FunDM** (first pass, 2610.17175): label-free KL distillation from a frozen
  LLM's answer probabilities into a head over 24/36 layers; ~99% accuracy,
  1.56x batched throughput, ~1/3 less peak memory. **Adopt**: tiny-rung
  distillation baseline.
- **μLM** (NeurIPS 2026; OpenReview yochffTF7t, not fully read): memory-first
  sub-100M LM design for edge devices. Background only for backbone choice.
- Other micro-entries found in the search: `bm-a/tiny-decide` (embedding +
  rule/pipeline approach, ~0.9 ms CPU, 90% on 60 synthetic tickets, 0 stars —
  toy baseline, unverified); `Christian1011/tinydecide` (not a model: it wraps
  a decision API, compiles a ~0.16 MB local surrogate after 2,000 logged
  answers, ~8 µs/call, certifies >= 98% agreement at 95% confidence with
  fallback on drift; useful "graduate from the API" pattern); "superion-s1-v6-int4e"
  (int4 quantized entry topping S1MB Dec 2026 at 77.5, not investigated).
- **TinyDecide / Bekko evaluation caveat**: tiny-headline numbers are mostly
  in-domain (known task types) or self-scored; do not compare them directly
  with Jev's zero-shot benchmark numbers.
