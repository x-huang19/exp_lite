# Implementation Plan — TrajLG Unified Evaluation and Experiment Harness

## Ordered Work

- [x] Freeze metric definitions, primary threshold, metadata schema, protocol version, and artifact schema in tests/fixtures.
- [x] Extract a count-based evaluator shared by all three model families.
- [x] Add tolerance, width, H0 component/sample, SNR/scene, weak-visible, and reappearance reducers.
- [x] Add distributed merge/reduce behavior and persist raw counts.
- [x] Implement model adapters with identical post-processing and mask alignment.
- [x] Build a unified resolve/audit/train/evaluate/summarize runner.
- [x] Separate model/data seed fields and enforce manifest identity.
- [x] Make the curriculum an explicit validated state machine with the 5-epoch and 27-epoch protocols.
- [ ] Add provenance, checkpoint, efficiency, and collision-safe run-directory artifacts.
- [ ] Run bounded unit, parity, dry-run, and tiny lifecycle smoke checks only; do not launch an experiment.

## Validation Suites

- exact/tolerant count fixtures, including empty and invalid regions;
- macro-vs-micro regression fixture;
- H0 sample FAR and 8-connected-component fixtures;
- scene/weak/reappearance subset fixtures;
- single-process/distributed parity;
- cross-model adapter parity on identical tensors;
- curriculum stage and total-epoch tests;
- manifest/seed/provenance validation and output collision tests;
- no-training runner resolution smoke check.

## Risky Files and Rollback Points

- `src/task/LineSpecDetec.py`: current dashboards and checkpoint monitors may depend on key names.
- `src/train.py` and curriculum callback: Trainer lifecycle differences can silently split protocols.
- shared runner/configs: a family-specific override can reintroduce confounding.

Persist raw counts and compatibility aliases to make metric migration auditable. Review evaluator extraction before runner migration, then review curriculum/provenance separately.

## Pre-Start Gate

- [ ] Parent planning summary explicitly approved.
- [x] Dataset manifest is readable in hx4 and its hash is captured without modification.
- [ ] The task is explicitly started before implementation begins.
