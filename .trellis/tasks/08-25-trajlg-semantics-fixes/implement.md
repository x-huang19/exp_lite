# Implementation Plan — TrajLG Semantic and Graph Correctness

## Ordered Work

- [x] Inventory the exact current B0/TrajLG decoder, head, loss, init, and optimizer parameter sets.
- [x] Add the authoritative construction-time variant schema and manifest output.
- [x] Implement the common A-rung scaffold and direct L3 readout.
- [x] Route A2 aligned L3 to the same decoder interface used by A1.
- [x] Implement A3/A4 restore boundaries and A5a/A5b single-variable decoder/head additions.
- [x] Make correlation encoding and mixer normalization valid-mask aware, including all-invalid fallback.
- [x] Add parameter-usage, adjacency, boundary, gradient, strict-load, and diagnostics tests.
- [x] Run only bounded unit and tiny forward/backward smoke checks; record results for the evaluation-harness dependency.

## Validation Commands

Use focused commands selected during implementation, including the existing trajectory and TrajLG test files. The required suites are:

- variant adjacency and resolved-manifest equality checks;
- A1 direct-readout and A2 alignment dependency tests;
- A3/A4 readout isolation tests;
- all-invalid/partial-valid correlation and mixer tests;
- full trainable-parameter gradient audit;
- strict checkpoint compatibility tests.

Do not invoke a training launcher from this task.

## Risky Files and Rollback Points

- `src/model/BiEGTrajLGNet.py`: checkpoint graph and experiment semantics.
- `src/module/blocks/trajectory_correlation.py` and `trajectory_aligned_mixer.py`: numerical stability and boundary semantics.
- decoder/head config: easy source of accidental A-rung confounding.

Checkpoint after (1) variant routing, (2) boundary safety, and (3) diagnostics/tests so each can be reviewed independently.

## Pre-Start Gate

- [ ] Parent planning summary explicitly approved.
- [ ] No source/config/test edits have occurred as part of planning.
- [ ] The task is explicitly started before implementation begins.
