# TrajLG Unified Evaluation and Experiment Harness

## Goal

Create one reproducible runner and evaluator so FreqLine, current BiEG, and every TrajLG rung are compared on identical data, post-processing, metrics, and provenance.

## Background

- The BiEG line metric computes per-sample ratios and averages them (`src/task/LineSpecDetec.py:558-586`), while another path aggregates count statistics (`src/task/LineSpecDetec.py:396-432`). These are different estimands.
- +/-1/2-bin and line-width diagnostics are not uniformly available across models; current H0 reporting lacks sample FAR and false connected-component statistics; scene buckets are absent.
- `_uses_new_bi_eg_curriculum` routes only TrajLG (`src/train.py:21-27`), while `scripts/train_bi_eg_pglg_lite_new.py` directly creates a Trainer for the baseline.
- The curriculum callback currently selects fixed SNR stages then mixed data, and `new_mixed_epochs` is not itself a stopping condition.
- The semantic-v3 manifest uses data seed `20260724`; historical model seeds must not be conflated with it.

## Requirements

### E1 — Global count-based evaluator

- Accumulate TP/FP/FN/TN and tolerance-match counts across samples, batches, devices, and processes before deriving precision/recall/F1.
- Apply one fixed primary threshold (`0.5`) and one shared post-processing implementation to all models. Threshold sweeps, if emitted, are diagnostics and cannot replace the primary result.
- Respect `valid_mask` identically for logits, targets, exact/tolerant matching, line width, LLA, and subset metrics.
- Emit exact and +/-1/2-bin precision/recall/F1, LLA, predicted/target line width distributions, and exact-to-tolerant gaps.

### E2 — H0 and structured subsets

- Emit pixel false-alarm rate plus sample H0 FAR (fraction of H0 samples with any detection), false 8-connected-component count per H0 sample, maximum probability, and top-k probability.
- Emit per-SNR metrics and deterministic scene/track-type buckets from semantic-v3 metadata.
- Define and version deterministic weak-visible and post-occlusion reappearance subsets from available track/observability metadata. Reappearance outputs include recall and first-detection latency after validity resumes.
- Fully invalid occluded pixels are excluded. Reports must not label performance on those pixels as recovery.

### E3 — Unified runner and protocol

- One entrypoint resolves FreqLine, current BiEG, and named TrajLG variants into the same Lightning/data/evaluation lifecycle.
- P1/P2 use fixed-scene online rendering at `-20 dB`, five epochs per initial rung, validation on the frozen semantic-v3 population, and model seed `7777` for the first screen.
- A single two-to-three-epoch extension is allowed only for a predeclared ambiguous upward trend; the runner records the reason and original five-epoch endpoint.
- P4 uses fixed stages `[-20,-22,-24,-26,-28]`, three epochs each, followed by 12 mixed epochs over `[-28,-19]`, for 27 epochs total. The runner, not an implicit Trainer budget, validates the stage total.
- P4 model seeds are `[6, 42, 7777]`; data seed remains `20260724` for all runs.
- Validation data and threshold policy remain fixed across curriculum stages and model families.

### E4 — Provenance and efficiency

Every run directory contains:

- resolved config and named variant manifest;
- model seed, data seed, semantic-v3 manifest path/hash/config hash;
- repository commit plus dirty diff fingerprint when applicable;
- environment/package/CUDA identity;
- parameter and trainable-parameter counts, FLOPs under one declared input shape, peak accelerator memory, and latency with warmup/repetition policy;
- checkpoint manifest, epoch/stage trace, raw mergeable metric counts, derived summary, and evaluator/protocol version.

Existing run directories are never silently reused or overwritten.

## Acceptance Criteria

- [ ] Synthetic fixtures prove global micro metrics differ from and replace per-sample macro averaging where expected.
- [ ] Single-process and distributed aggregation return identical counts and derived metrics.
- [ ] FreqLine, BiEG, and TrajLG adapters produce the same evaluator result for identical synthetic logits/metadata.
- [ ] Valid-mask, empty-target, empty-prediction, H0, tolerance, width, connected-component, scene-bucket, weak-visible, and reappearance fixtures are finite and correct.
- [ ] Dry-run resolution produces identical dataset/evaluator/protocol identity for all model families and separates `model_seed` from `data_seed`.
- [ ] Curriculum stage tests prove the exact 27-epoch P4 schedule and fixed validation population.
- [ ] The harness can perform bounded no-training config/data/evaluator checks; this task launches no experiment training.

## Out of Scope

- Model architecture corrections, choosing a winning rung, formal experiment execution, dataset regeneration, or retroactively treating historical logs as controlled reruns.

## Blocking Open Questions

None.
