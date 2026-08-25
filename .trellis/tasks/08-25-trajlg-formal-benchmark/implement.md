# Implementation Plan — TrajLG Formal Benchmark and Stress Validation

## Registration and Preflight

- [ ] Verify the screening survivor manifest or close with `no_survivor`.
- [ ] Freeze current FreqLine/BiEG/TrajLG configs, common evaluator/protocol versions, semantic-v3 hash, model seeds, run order, and cohort ID.
- [ ] Audit hx4 environment/GPU availability and register collision-safe run directories.
- [ ] Dry-resolve all nine rows and reject any identity mismatch.

## Execution

- [ ] Execute the nine registered 27-epoch runs without outcome-driven changes.
- [ ] Validate checkpoint, stage, provenance, raw-count, and efficiency artifacts as each row completes.
- [ ] Evaluate all checkpoints with the frozen common evaluator and stress slices.
- [ ] Run the eligible formal inference probes for each TrajLG seed.

## Analysis and Handoff

- [ ] Recompute all metrics from raw counts.
- [ ] Produce per-seed tables, mean/std, same-seed deltas, efficiency trade-offs, stress views, and mechanism consistency.
- [ ] Add the historical 0.9303 reference only to the separated context appendix.
- [ ] Write the retain/drop/inconclusive decision, limitations, artifact index, and parent-task handoff.

## Stop/Rollback Points

- `no_survivor` ends the task before compute.
- An identity/evaluator change invalidates the cohort and stops remaining launches pending review.
- Infrastructure-only reruns retain the failed attempt and reuse the exact registered configuration.

## Pre-Start Gate

- [ ] Parent planning summary explicitly approved.
- [ ] Screening task complete with one frozen survivor.
- [ ] The formal cohort is preregistered.
- [ ] The task is explicitly started before any training launch.
