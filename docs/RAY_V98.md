# brizolite Ray Core-9.8 · Language Transfer

## Locked design

Primary endpoint is the same nine-family paired macro as [v9.7](RAY_V97.md),
368 prompts. Compare with seed-matched 68M base parents and secondary
68M Qwen controls, seeds 17/29/43. Same parser and forced decisions.
Additional training makes this a package comparison. One H100 job
bounded at 780 s, no automatic retries. Confirmed $24 credits and zero cap.

Each of 1,536 updates draws 64 earlier and 32 later examples from the
v9.7 80k corpus, 16 verified Qwen-derived examples and 16 binary items.
Qwen3-4B-Instruct-2507 (v9.7 revision) generates prize descriptions
and structured explanations (winning and excluded ranks). Check both sets
before rendering controlled paraphrases with exact program labels.
This is sequence-level synthetic supervision. No free-form proofs.
Use mean direct logit for binary transfer, truncated to 96 tokens.
SNLI entailment, BoolQ and SQuAD 2 answerability each provide 4096
balanced training inputs from [prior sources](RAY_V81.md). Local files
only, no MS MARCO. Report input hashes. Evaluate RTE and COPA validation
with the same probe across models. No tuning on validation.

Adapt the frozen-encoder Prism v0.7 binder for four passes over 8192
synthetic commands (seed 98), retaining both dynamics heads. Cross old
and adapted binders with each Ray on v9.7 plans. Test independent
human commands where compatible. Benchmark fixed 64-token ONNX
and dynamic INT8 separately from normal inference.

## Reproduction and scope

Use the pinned Ettin snapshots from v9.7, SCONE files from [Prism
v0.8](PRISM_V08.md), and the [v8](RAY_V8.md) SNLI train snapshot
(CC BY-SA 4.0) plus the v8.1 sources. Keep downloaded corpora in runs/.
Use the v9.7 rows archive, three 68m_base deltas and Prism v0.7 weights.
Run `python -m experiments.ray98_data` to build the private bundle.
Only after checking free credits and zero spend cap, run
`MODAL_ZERO_SPEND_CONFIRMED=yes python -m experiments.modal_ray98`
once with the Modal environment. Preserve the original deltas. Evaluate
the downloaded files under checkpoints/ray-v9.8 with
`python -m experiments.ray98_eval` and `python -m experiments.ray98_onnx`
(onnx 1.24.0, onnxruntime 1.32.0). Export outputs go to runs/ray98.

[Training](../checkpoints/ray-v9.8/training.json) ·
[Teacher](../checkpoints/ray-v9.8/teacher.json) ·
[Scores](../checkpoints/ray-v9.8/summary.json) ·
[Planning](../checkpoints/ray-v9.8/prism.json) ·
[Export](../checkpoints/ray-v9.8/onnx.json)

NVIDIA H100 80GB HBM3. Ray has 68,215,839 parameters with 8,988,703
trainable. Mean additional training time 46.39 s per seed. Peak allocated
1.135 GB for the student. Teacher setup and inference 39.05 s.
48 distinct validated records from 64 prompts yielded 192 examples.
The rank patterns and prize vocabulary overlap the medal task by design.
Treat that panel and planning as near transfer. Qwen supplied the prize
phrases and partitions, while the sentence structures were hand-written.
This experiment cannot isolate the contribution of the teacher.

## Results

Percentages averaged over three seeds. Legacy, human Tangrams and medals
report paired correct. Brier is direct bit error. Speed is end-to-end
single-input Ray inference on arm64 CPU, one thread, seed 17, 20 warm-ups,
256 measurements. All three measured in the same session.

| 68M | Primary paired | Exact | Coverage | Brier ↓ | Legacy | Human | Medals | Implicit | p50 / p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|9.7 base|22.99|36.69|28.62|.343|70.54|87.99|48.61|59.56|31.06 / 38.53|
|9.7 Qwen|24.46|38.66|26.81|.330|72.22|80.76|45.83|58.67|30.63 / 34.52|
|9.8 Core|20.68|36.65|27.54|.313|75.89|84.78|55.56|58.44|30.98 / 37.85|

Core loses 2.31 pp vs its parent (95% paired operand-group bootstrap
−3.78 to −0.77 pp, 5000 draws conditional on seeds and templates).
All three seeds dropped. The v9.5 families fell most (22.92 to 18.29%).
Better retention and calibration coexist with less consistent paired
answers. The comparison combines extra updates, changed sampling, and
loss changes including removal of the explicit contrastive objective.

| External validation | n | Majority | 9.7 base | 9.7 Qwen | 9.8 |
|---|---:|---:|---:|---:|---:|
|RTE|277|52.71|47.65|47.89|57.40|
|COPA|100|55.00|48.67|52.00|50.67|

These are external to this training run but appeared in historical Ray
studies. The binary readout is trained only in 9.8. For COPA choose the
higher score of the two alternatives. COPA remains below majority.
This probe does not measure retrieval or end-to-end RAG.

## Prism

The 17M command encoder remains frozen. Only the v0.7 binder was updated
(seed 98, 3.63 s including feature extraction). CE and JEPA tie in both
conditions. 27,576 correlated choices across the v9.7 plans.

| Ray | Simulator | Original binder | Adapted binder |
|---|---:|---:|---:|
|9.7 base|65.37|52.25|50.13|
|9.7 Qwen|61.70|49.73|47.86|
|9.8|71.77|56.30|53.72|
|Reference|100|74.01|69.60|

| Binder | Binding | Unhandled / 3072 | Final | All steps | Changed | Causal |
|---|---:|---:|---:|---:|---:|---:|
|Original|72.40|8|60.81|60.68|60.18|37.75|
|Adapted|64.23|0|49.93|49.48|48.71|25.10|

Gold actions achieve 100%, copying achieves 11.39% final. On 3423 SCONE
Alchemy test actions with compatible opcodes, original exact binding was
114/3423 (3007 unhandled), adapted 31/3423 (3038 unhandled). This is
a text-only stress test using ordinal names. Neither binder receives
color inventory or conversation history. Both lack the information to
resolve many references. Keep the original binder. Prism latency unmeasured.

[Question-level paired bootstrap](../checkpoints/ray-v9.8/external-ci.json)
with 5000 draws conditional on seeds gives +9.75 pp [1.93, 17.81]
on RTE and +2.00 pp [−6.00, 10.00] on COPA. Reproduce with
`python -m experiments.ray98_uncertainty`.

## Fixed-shape export

Batch one, 64 tokens, 20 warm-ups, 368 timed neural forwards on one
arm64 CPU thread. Tokenization and decoding excluded from timing.
Agreement compares decoded decisions against PyTorch with the same
padding. This is a fidelity diagnostic. Keep PyTorch as default.

| Backend | p50 / p95 ms | Agreement | MB |
|---|---:|---:|---:|
|PyTorch|28.65 / 45.39|100%|—|
|ONNX FP32|70.42 / 80.77|100%|273.3|
|ONNX dynamic INT8 matrix weights|29.24 / 32.82|61.41%|146.3|
|ONNX INT8 MLP only|48.87 / 51.90|61.41%|206.2|
