# brizolite model versions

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

Use `brizolite <family> <size>-<research version>`. Ray and Prism have
independent research histories. Every 17M model belongs to Nano and every
68M model belongs to Core, including historical comparison arms.

| Public name | Meaning |
|---|---|
| brizolite Ray Pulsar-18 | 4B-class native decision research, Qwen3.5 and KnowLine arms |
| brizolite Ray Nova-12 | First 0.6B Qwen3 decision experiment |
| brizolite Ray Nano-9.7 | Latest 17M Ray milestone, currently paused |
| brizolite Ray Core-9.7 | 68M comparison in the same experiment |
| brizolite Ray Core-9.8 | 68M language transfer |
| brizolite Ray Core-10 | Universal candidate scoring |
| brizolite Prism Nano-0.10 | Independent 17M world model milestone |

Starting at Ray 18, use Pulsar for the 4B class. Keep Nova as the historical name through 17.1, including its 4B experiments. Pulsar names the size tier going forward. Version 18 marks the new decision architecture.

A size change alone keeps the research version. Do not rename published
weights, folders or Git tags. Cite the seed and arm separately.

## Optional distribution versions

Start at **0.1.0** for the first packaged inference release of each
family and size. This number describes software compatibility. It never
replaces a model identifier. For example, a future Ray Core package
0.1.0 may ship brizolite Ray Core-10. Record the exact model and digest
in each package manifest. Use separate tags such as
`ray-core-sdk-v0.1.0`. Research checkpoints do not create package
releases. Keep existing CLI package versions intact.
