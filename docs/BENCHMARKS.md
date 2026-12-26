# How to maintain the README comparison

## Release checklist

1. Before training, name the primary metric, freeze task families and split IDs, and record the control, budget and seed list. Record the input format, license, checkpoint revision, data digest and runnable commands in the release report.
2. Keep the CLI default explicit and separate from the newest experiment. Add a row in Experiments and a short finding with a regression or limitation. Link weights, report and Inspector. Keep historical rows intact.
3. Re-evaluate the previous checkpoint and controls with the same scorer. Add a column only when every row can be measured consistently. Start a new table for changed splits or metrics. Use “unmeasured” for missing values. Report changes in percentage points before rounding.
4. Keep a compact current scorecard in README. Put per-seed results, per-family results, uncertainty, calibration and timing details in the report. Record failed trials. Promotion requires a clear primary gain and review of regressions, latency and calibration.
5. Label exploratory results when a test informed model selection. Rotate in fresh families for confirmatory runs. Verify CLI and Inspector predictions, run the structural checks and freeze all published artifacts.

## Required panels

| Panel | Measures | Protocol |
|---|---|---|
| Universal transfer | Primary macro accuracy across held-out rule families, chance and majority baselines, per-family accuracy | Hold out the entire operation. Report familiar rules on fresh vocabulary separately. Count both formulations equally. v6.6 uses four equally sized, balanced families per split. |
| Meaning preservation | Both correct, flip rate after rephrasing, both correct after a required answer change | Pair by source and include the denominator. A constant classifier can have zero flips. |
| Retention | v5.1 task transfer and negation 4/4, v6 lamp pairs, v6.1 domains and tables 4/4, v6.4 objects, v6.5 phrasing | Preserve the old scorer and report losses alongside gains. |
| Confidence | Accuracy, mean confidence, 10-bin top-label ECE, NLL, binary Brier | Fit temperature on calibration data only. Name the calibrated answer types and report raw versus scaled when available. Skip probability metrics for label-only APIs. |
| Performance | p50/p95 per request for one and eight questions, cold start separately, peak RSS, weights, training peak VRAM | Same hardware, threads, precision, workload and tokenizer budget. Report warmups and repetitions. Separate local inference, Inspector and end-to-end remote latency. |

Use seeds 17, 29 and 43 for Nano. Pair changes by scenario, keep paraphrases and seeds together, and bootstrap 5,000 times within family. Report the 95% interval and the number of families. This measures uncertainty over sampled scenarios, conditional on the selected families and seeds.

## External reference policy

The [README roster](../README.md#how-nano-compares-with-other-system-1-approaches) prioritizes task fit and reproducibility. It is not a popularity ranking. Check primary sources at each release. Record model ID and revision, server version, quantization, prompt adapter, answer order, unsupported items and errors. Distinguish open code from open weights and check individual licenses. Report zero-shot and fine-tuned results separately.

Use Jev as a hosted reference. Identify OpenJev by both server revision and its specific backend. Start local decision comparisons with d1-2B and JevK5, then Clef-Flash and pplx-decider when resources permit. Keep GLiClass and NLI as adjacent baselines for supported tasks. Use identical public inputs and the same split, with no test tuning. Do not copy vendor scores into measured tables or compare hosted time to local time as a speed ratio. Do not send private inputs to external APIs.
