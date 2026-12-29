# Nano research versions

The version identifies the research question. Model size, architecture,
training arm, seed and hardware are separate metadata. This convention starts
with v6.1 and keeps the existing release names intact.

| Change | Version | Example |
|---|---|---|
| New capability with its own primary success criterion, or a change to the input/output contract or inference mechanism | Next major | v7 if Nano starts inducing a task from demonstrations at inference |
| Same research question and inference contract, with a new training or evaluation experiment | Next minor | v6.1 extends composition to new operators and domains. v6.2 tests balanced training on full truth tables |
| Correction to code or labels that affects reproducibility within the same experiment | Patch | v6.1.1 with the change documented and affected metrics rerun |
| Another seed, hardware backend, control, model size, documentation or Inspector update | Same version | v6.1 Joint 17M · control · seed 29 |

Decide before training. Increasing accuracy, spending more compute or adding
examples alone never triggers a major version. An unsuccessful experiment keeps
its assigned version. A control shares the version of its experiment.

Each new report should identify the starting checkpoint, data split, primary
metric, matched control, seeds, training budget, hardware and limitations.
Keep previous weights and scores immutable. If a benchmark changes, run the
previous baseline on the new benchmark before reporting a difference.

Use dotted names in prose and git tags such as `nano-v6.1` for published
releases. Legacy folders use compact names such as `nano-v61`. For future
versions use dotted folder names to avoid ambiguity between v6.1 and v61.

## Public model names

Use `brizolite <family> <size>-<version>`. Ray and Prism have
independent versions. Nano denotes Ettin 17M. Core denotes Ettin 68M.
For example, brizolite Ray Nano-9.7 and brizolite Ray Core-9.8.
A hypothetical brizolite Prism Nano-9.6 would follow Prism's own milestones.
Keep historical checkpoint paths, provenance and release tags intact.
Changing size alone does not bump a version.
