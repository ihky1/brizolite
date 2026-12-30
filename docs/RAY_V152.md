# brizolite Ray Nova-15.2 · Semantic Preservation

## Protocol locked before training

Seed 17. One detached H100 job on ihky1, 900 s maximum, no retries, $1.44 reserve with confirmed zero spend cap. The confirmed $5 floor less $0.9614 for Nova-15 and $1.9726 for Nova-15.1 leaves at least $2.06. Frozen Qwen3-0.6B with [Nova-15](RAY_V15.md) merged adapter and both original heads. No new training on the Nova-15.1 checkpoint.

Primary endpoint is learned mixture macro accuracy versus Nova-15 Direct and live Jev 1.16 Choice on four new public test sources, 80 examples each. Secondary comparison to the Nova-15 verifier. Report 5,000 paired within-block bootstrap intervals conditional on one seed. [Source revisions, file hashes and licenses](../checkpoints/ray-v15.2/external.json). Movie reviews and PAWS paraphrase decisions are class balanced. Emotion uses six choices. CLINC uses gold and three random alternatives excluding out-of-scope labels. These are new sources for this line, with familiar task formats. No official leaderboard comparisons. No test labels, Jev replies or credentials sent to Modal. Retention uses the 1,920 preceding public cases and 320 synthetic interventions from Nova-15.1.

1. Fit a small ridge classifier from generated examples to select a grammatical transformation or quote the question and answer. This is constrained generation in English.
2. Check role, polarity and slot preservation by reversing supported transforms. If any candidate fails, use the original prompt for every candidate. Also reject if total variation between original and rewritten parent probabilities exceeds 0.30. This is a conservative proxy and cannot certify semantic equivalence.
3. Compare raw Yes/No, a gold-trained residual and a distilled residual. The final layer is optional.
4. Fit a soft router over four distributions (direct, original verification, guarded raw, guarded distilled). Features include uncertainty, disagreement, option count and rewrite acceptance. No task IDs or gold labels enter inference. All routes are computed.
5. Distill equal contributions from both Nova-15 distributions at temperature 1.5, mixed with gold supervision. This controls for hard-label training with the same initialization.
6. Score on the new sources and previous panels with identical options. The fixed equal mixture is an additional control.

Reuse 16,384 public teacher inputs from [Nova-15](RAY_V15.md) and 8,192 generated [relation decisions](../experiments/ray151_data.py). Split normalized context or question into 17,103 head training, 4,984 routing and 2,489 calibration decisions. These partitions are independent within this round, with prior parent exposure. Three head epochs and sixteen gate epochs. [Training hashes](../checkpoints/ray-v15.2/data.json). Temperature scaling uses the calibration partition. Original Nova-15 probabilities use their own archived temperatures. Research only.

## Results

[Full scores](../checkpoints/ray-v15.2/summary.json) · [Predictions](../checkpoints/ray-v15.2/predictions.json) · [Jev replies](../checkpoints/ray-v15.2/jev.json)

| Route | Movie /80 | PAWS /80 | Emotion /80 | CLINC /80 | Fresh /320 | Prior /1920 | Synthetic /320 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Nova-15 Direct | 63 | 59 | 49 | 71 | 242 | 1235 | 198 |
| Nova-15 Verifier | 64 | 48 | 48 | 76 | 236 | 1195 | 160 |
| Parent verifier on compiled claims, before veto | 65 | 48 | 50 | 76 | 239 | 1169 | 307 |
| Guarded raw Yes/No | 64 | 53 | 49 | 75 | 241 | 1165 | 186 |
| Guarded hard-label head | 65 | 40 | 46 | 74 | 225 | 1194 | 187 |
| Guarded distilled head | 64 | 44 | 47 | 74 | 229 | 1172 | 181 |
| Equal probability mixture | 64 | 52 | 50 | 77 | 243 | 1216 | 177 |
| **Nova-15.2 learned mixture** | 64 | 55 | 46 | 76 | **241** | **1229** | **191** |
| Jev 1.16 | 75 | 71 | 51 | 80 | 277 | 1650 | — |

Nova-15.2 gained 15 and lost 16 decisions versus Direct on the fresh panel, −0.31 pp (95% interval −3.75 to +3.13). The difference from Jev is −11.25 pp (−15.63 to −6.88). Direct and routed retention differ by −0.31 pp (−1.77 to +1.15). All outputs valid. Random choice averages 35.42% fresh. The majority answer position per block gets 40%. Multiclass Brier is .336 routed, .333 Direct and .220 Jev. Top-label ECE is .080, .053 and .078 respectively. Distillation gains 1.25 pp over hard labels on new cases but loses 1.15 pp on retention. The learned gate gives the distilled head 49.8% average weight on the new panel despite its weak standalone result. No clear universal improvement. Keep the existing CLI.

### Why the synthetic gain vanished

The four synthetic templates are a diagnostic from Nova-15.1. All 320 items passed the syntax check. The distribution veto rejected 136. Holding the parent verifier fixed, accepting all well-formed transformations gave 307/320, including 68/80 complete groups with both wordings and both roles correct. Applying the veto cut this to 183/320. It blocked 124 corrections and prevented zero new errors. The final routed model got 24/80 complete groups. For public retention the same veto prevented 27 errors and blocked 17 fixes. Disagreement with a weak original answer is unreliable evidence of changed meaning.

This audit was added after scoring. An exploratory policy using the rewritten parent whenever the syntax check passes and Direct elsewhere got 245/320 fresh, 1,207/1,920 prior and 307/320 synthetic. These scores are post hoc. Validate the rule on new domains before adopting it. A useful next test would compare question–claim meaning directly on annotated minimal pairs with a fixed answer scorer.

## Compute and reproduction

[One Modal job](https://modal.com/apps/ihky1/main/ap-RXD1iorwCurJsBoHOmcOMf) · [Timing and parameters](../checkpoints/ray-v15.2/training.json). H100 80 GB, BF16 backbone, 596,049,920 parameters with merged adapter. Reuse 134,022 direct and 133,377 verifier parameters. Train two 133,377-parameter heads, one for the control, a 556-parameter router and 456 ridge coefficients from 720 grammar lessons. Final routed inference includes 596,451,708 parameters and coefficients. GPU job timed work 61.23 s including 1.80 s for heads, gate and calibration. Peak allocated 2.53 GB. Metered $0.09927934 credit, $0 billed.

Routed p50/p95 were 34.18/41.95 ms on the first 25 movie cases, five warmups then twenty single decisions including batched option scoring and synchronization, excluding tokenization and template generation. Jev network p50/p95 446/1229 ms across 320 successful requests with four workers, 116,036 reported input tokens. A connection reset after 116 responses required resuming from the request cache. No matched latency comparison, CPU RSS, cold start or eight-request latency. Test labels are unavailable to model fitting. One seed and a small set of domains limit inference.

Use the original Nova-15 base and training cache. Retrieve the parquet test files named in external.json at the listed revisions, under runs/ray152 with the source key as filename. Verify hashes before regenerating inputs. Existing cached Jev scores suffice, and live re-evaluation requires prior API authorization. Run the packer, check the free budget and use a fresh volume for a new job.

```sh
python -m experiments.ray152_data
python -m experiments.ray152_pack
MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray152
cp runs/ray152/verified/* checkpoints/ray-v15.2/
python -m experiments.ray152_eval
```

[Research inference](../experiments/ray152_predict.py) uses the Nova-15 parent files and the new bundle. The default mode is routed. The rewritten and structural modes are diagnostics. The inherited verify method is the original single-answer Nova-15 margin.

```python
from experiments.ray152_predict import Semantic
ray = Semantic()
scores = ray.choose("Jo left after Lee.", "Who left first?", ["Lee", "Jo"])
```
