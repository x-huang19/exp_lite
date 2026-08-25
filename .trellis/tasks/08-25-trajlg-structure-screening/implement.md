# Implementation Plan — TrajLG Controlled Structure Screening

## Preflight

- [x] Verify both prerequisite tasks are complete and capture their accepted commits/artifact versions.
- [x] Audit semantic-v3 manifest identity and hx4 GPU/runtime availability.
- [x] Resolve B0/A1/A2/A4 and diff all controlled fields.
- [x] Register run directories and the five-epoch decision/extension rule before launch.

## P1

- [x] Launch B0/A1/A2/A4 under the frozen common runner.
- [x] Verify artifacts and checkpoint manifests after each run.
- [x] Produce the fixed-endpoint table, slopes, paired bootstrap summaries, subsets, H0 guardrails, and diagnostics.
- [x] Record continue/stop; if eligible, register the bounded extension before launching it.

## P2 and P3

- [ ] Run A3 if the trajectory path is eligible; compute A3-A2 and A4-A3.
- [ ] Run A5a/A5b only along the eligible predecessor chain.
- [ ] Freeze the survivor and run the declared inference probes.
- [ ] Write keep/drop/inconclusive decisions and the formal handoff manifest.

## Validation

- Use the common runner's audit/evaluate/summarize modes and artifact validators.
- Recompute summaries from persisted raw counts and compare with logged metrics.
- Confirm no run used a different data hash, evaluator, threshold, seed field, budget, or scaffold.

## Stop/Rollback Points

- Stop after P1 when trajectory/integrated evidence fails the gate.
- Stop a branch immediately on H0/mechanism failure; retain artifacts.
- Any architecture or evaluator change returns this task to planning/preflight; it is not patched mid-ladder.

## Pre-Start Gate

- [ ] Parent planning summary explicitly approved.
- [x] Both dependency tasks are complete.
- [ ] The task is explicitly started before any training launch.
