# brizolite Ray Nova-14.2 · Semantic Decision Distillation

## Protocol fixed before training

The primary comparison is distilled plus interaction versus Nova-14.1
Single on macro top-one accuracy. Also compare to Nova-14.1 Combined and
live Jev 1.16 Choice. Score 80 decisions per source for PIQA validation
(practical solutions), SciQ test (no supporting paragraph), CoLA validation
(grammatical acceptability) and Poem Sentiment test (four classes).
Use random candidate order and the first 80 shuffled unique contexts
per dataset fitting the 192-token budget in both formats. Keep labels
local. Jev only sees public contexts, criteria and options. No Jev teacher
labels. A separate $1 TypeSafe ceiling applies across studies.
Report paired 95% intervals from 5,000 within-task bootstrap draws,
calibration, top-one accuracy, coverage, uniform and majority baselines.
Repeat the Nova-14.1 external panel for retention. No tuning on either.

One H100 job in ihky1, timeout 235 s, zero retries, zero spend cap.
Reserve $0.376 against a conservative $0.40 credit floor. Seed 17.
Frozen Qwen3-0.6B Single, same adapters, cached features, optimizer,
five epochs, batches and initial correction weights across four arms.
A 128-dimensional projection sees each candidate, either itself or the
masked mean across candidates, and their product. A shared residual
head corrects the Single logits. No positional features. Cross entropy
uses either gold or a 50/50 mixture of gold and probabilities from
Qwen3-4B-Instruct-2507 (Apache 2.0, cdbee75f17c01a7cc42f958dc650907174af0554).
Teacher scores the next option letter at temperature 1.5 twice, reversing
and realigning the choices before averaging. Only train examples go to
the teacher. The runtime has no teacher dependency or Prism stage.

[Manifest](../checkpoints/ray-v14.2/data.json) records revisions, licenses,
digests and counts. [Generator](../experiments/ray142_data.py) uses
[RAY_TRAIN](RAY_TRAIN.json) and [RAY_TASKS](RAY_TASKS.json) train files.
This is a research-only study. SciQ is noncommercial and used solely for
evaluation. Public pretraining overlap is unknown. Generated options for
large label spaces include the correct label and four random distractors.
The training corpus contains related science, sentiment and commonsense
tasks. New datasets do not imply entirely unfamiliar skills.

## Data and reproduction

The training set has 4,457 public decisions from 31 sources/configurations
and 14,776 separately encoded candidates. It replaces the Nova-14.1
update mix of 128 ARC comparisons, 1,024 generated decisions and 1,024
binary replays. Historical pretraining examples can recur. The local
builder rejects identical encoded training and evaluation inputs for
Single and excludes matching normalized context strings. Nine PIQA
items were skipped in selection. No raw source files are redistributed.

Place test parquet files named piqa, sciq, cola and poem in runs/ray142.
Use PIQA converted plain_text validation, SciQ and Poem Sentiment data/test
and GLUE cola/validation with SHA256 as recorded in the manifest. Use
the Nova-14.1 local external panel for retention. Run experiments.ray142_data
with the archived training caches. Teacher prompts contain only the
training text and candidate list. Gold indices are separate. Evaluation
uses the stored probabilities from experiments.ray142_jev. Run
experiments.ray142_eval to check output hashes and score both panels.
The Jev request cache with raw inputs stays local.

The comparison head is a correction on frozen Single representations.
Its set version uses the mean of valid candidate vectors. The matched
independent control repeats each candidate's own vector. Both have
identical parameter counts. A permutation of the candidate list just
permutes the outputs. The independent logits can still compete in the
final softmax. Neither model generates text. For an explicit list use
the local Qwen snapshot, Single adapter and one saved head.

```python
from experiments.ray142_predict import Decision
ray = Decision()
weights = ray("The parcel arrived broken.", "Which issue is reported?",
              ["Late arrival", "Damage", "Wrong item"])
```

With no list the API delegates to the unchanged Single binary path.
Training does not update that path. The default CLI is unchanged.

## Results

[Scores](../checkpoints/ray-v14.2/summary.json) · [Jev](../checkpoints/ray-v14.2/jev.json) · [Weights](../checkpoints/ray-v14.2/) · [Runtime](../checkpoints/ray-v14.2/training.json)

Counts per 80 questions. Each panel contains 320 judgments. All systems
answered all items. Uniform choice on the new panel averages 37.50%.

| Model | PIQA | SciQ | CoLA | Poem | Macro | Brier ↓ | Previous panel |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nova-14.1 Single | 51 | 41 | 57 | 46 | 60.94% | .520 | 72.50% |
| Nova-14.1 Combined | 51 | 50 | 42 | 30 | 54.06% | .570 | 70.94% |
| Hard labels | 45 | 33 | 56 | 52 | 58.13% | .596 | 61.25% |
| Distillation only | 44 | 41 | 57 | 55 | 61.56% | .538 | 62.81% |
| Interaction only | 45 | 38 | 57 | 53 | 60.31% | .579 | 64.06% |
| Nova-14.2 distilled + interaction | 46 | 43 | 57 | 54 | 62.50% | .547 | 60.94% |
| Jev 1.16 | 77 | 75 | 65 | 53 | 84.38% | .216 | 94.38% |

Nova-14.2 changed 40 Single errors to correct answers and broke 35
correct answers, +1.56 pp (95% interval −3.75 to +6.88). Relative to
Combined the difference is +8.44 pp (+1.25 to +15.31). Relative to
Jev it is −21.88 pp (−27.81 to −15.94). The paired contribution of
distillation with interaction is +2.19 pp (−1.25 to +5.63), and of
interaction with distillation +0.94 pp (−1.25 to +2.81). One seed,
four fixed domains. The intervals cover sampled questions only.

Retention fell by 11.56 pp against Single (−17.19 to −6.25). Most of
the loss came from news (55 to 34 correct) and TREC (40 to 31).
The original Combined scored 225 versus 227 on this rerun. Batching
and GPU changed, and the discrepancy has not been isolated. Use the
matched rerun. Keep Single as the research reference.

### Post hoc class audit

On CoLA, always predicting acceptable gives 56/80. Both Single and
Nova-14.2 recognized only 1/24 unacceptable sentences. On poetry the
majority class alone gets 53/80. Nova-14.2 gets 54, with 44/53 neutral,
6/14 negative and 4/13 positive. Jev gets 53 but recognizes all 13
positive and 13/14 negative examples. Mean recall over the three
represented classes was 52.22% for Nova-14.2, 67.55% for Single and
81.27% for Jev (approximate). No mixed examples were drawn. Excluding
poetry post hoc gives 146/240 versus Single's 149/240. There is no
convincing improvement in transfer. Next isolate preservation of the
parent distribution during training on balanced, unseen class sets.

### Runtime

Modal provided NVIDIA H200 for the H100 request. Qwen has 596,049,920
parameters plus 1,278,209 frozen Single adapter/head parameters and
157,953 trainable parameters per correction, 597,486,082 total at inference.
The [teacher](../checkpoints/ray-v14.2/teacher.json) matched 3,495 of
4,457 training labels. Mean total variation between reversed orders was
0.123. Teacher load 39.38 s, inference 17.83 s, student feature cache
8.74 s, each correction 0.27–0.34 s, total measured 76.37 s. Peak
allocated GPU memory across phases 9.04 GB. The correction training
time alone excludes most compute.

PIQA two-choice timing, 5 warmups and 20 measurements on tokenized
inputs including device transfer. Nova-14.2 p50/p95 27.90/28.21 ms,
Single 33.89/38.38 ms. Fixed measurement order with shared GPU warmup
does not establish a speedup. Jev network p50/p95 203.52/276.09 ms,
not hardware matched. [API rate](https://docs.typesafe.ai/models.md)
implies about $0.0023 for 110,879 input tokens. Modal app
ap-qJxZjrP6y6XBin2lqaxDQm metered $0.12265095 after billing settled (initial report $0.08112869), billed $0.
All output checksums verified. Local CPU inference chose Damage
with the same probability after reversing the options.
