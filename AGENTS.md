# brizolite research conventions

## README and research documentation

- Treat the root README as the project’s front page for people with no AI background. Keep it short, visual and in plain English. Lead with what brizolite does, show one everyday example, explain Ray and Prism and state the direction of the project. Separate current abilities from goals.
- Keep a few stable links for trying the project, the roadmap and research. Put installation and tool instructions in [Getting started](docs/GETTING_STARTED.md).
- Keep version histories, experiment summaries, benchmark tables, competitor comparisons, scores and training logs out of the root README. A new experiment alone never calls for a README edit. Update it only when the public explanation, direction, branding or entry points change.
- Write findings and limitations in the individual model report under `docs/`. Link it under the right family in the [research index](docs/RESEARCH.md). Keep measurements and redistributable weights with their versioned artifacts.

## Versions

Follow [VERSIONING](docs/VERSIONING.md). Use Ray for the Nano decision line and Prism for state prediction. Keep their version counters independent.

- For stable lines, bump the major version for a new capability, inference mechanism or I/O contract. Bump the minor version for a follow-up within the same contract. During Prism 0.x, use a new minor for each research milestone, including breaking experiments. Reserve 1.0 for an explicitly stabilized contract.
- Patch reproducibility or label corrections, document the affected scores and rerun them. A seed, encoder size, control, device, documentation or UI change alone keeps its version. Negative results retain their planned version.
- Use dotted paths such as `checkpoints/prism-v0.7/`. Keep previous artifacts immutable. Record the parent checkpoint and any change to the parser, external supervision or inference path.

## Commits and publication

- Inspect the working tree before staging. Group one coherent milestone with its generator, tests, report, research index link and redistributable checkpoints. Keep unrelated work separate.
- Use an English imperative subject with the model, version and purpose, for example `Train Prism v0.7 and benchmark neural object binding`. For maintenance, describe the actual change. Explain breaking changes and corrected results in the body.
- Review staged paths, run `git diff --cached --check` and relevant tests. Never stage credentials, caches, downloaded base models, temporary runs or data without redistribution rights.
- Commit and push when requested. Respect the requested version boundary. Check the branch, destination, resulting SHA and upstream status. Keep experimental defaults separate from CLI releases.

## Experiments and metrics

- Apply [BENCHMARKS](docs/BENCHMARKS.md). Before training record the primary endpoint, control, split, budget, seeds and data provenance. Track dataset revision, license, generator and digest. Use matched inputs and seeds. Report sample counts, repetitions and uncertainty. Distinguish held-out names, wording, operations, domains and lengths.
- For Ray, report macro transfer, paired correctness, retention, calibration and latency. For Prism, report binding accuracy, exact final state, all-step accuracy, changed states, causal pairs and a copy baseline. Separate gold-action diagnostics from predictions on raw commands. Report unhandled inputs. Compare on the same hardware and scorer or flag unmatched measurements.
- Include total and trainable parameters, actual device, warm-up, sample size, p50/p95, training time and limitations. Keep numeric results in machine-readable files. For comparisons use percentage points before rounding. Attribute results only to controlled changes. Mark unmeasured metrics explicitly.
- Link artifacts from the model report. Do not equate synthetic scores with unrestricted language understanding. Run the prior baseline only where its contract permits the same task.
- Free-only Modal runs use the workspace's confirmed zero spend cap. Reuse the last confirmed credit balance minus subsequent metered usage. Check billing before and after each run, budget conservatively and use one bounded job without automatic retries. Do not routinely ask for confirmation. Stop if credits cannot cover the budget, the workspace changes or the cap is no longer reliable. Never substitute paid compute.

Public names follow `brizolite <Ray|Prism> <Nano|Core|Nova|Pulsar>-<version>`.
All 17M models are Nano and all 68M models are Core. Keep published Nova names through 17.1. Use Pulsar for new 4B-class Ray models starting at 18. Continue the research version across sizes. New family-specific inference packages start at 0.1.0 separately. See docs/VERSIONING.md.
