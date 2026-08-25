# Implementation Plan — TrajLG Structure-Validation Program

## Execution Order

- [ ] Obtain explicit approval of the final parent planning summary.
- [ ] Start and complete `08-25-trajlg-semantics-fixes`.
- [ ] Start and complete `08-25-trajlg-evaluation-harness` (may proceed independently of the semantics task).
- [ ] Review both prerequisite acceptance reports and freeze protocol/variant manifests.
- [ ] Start `08-25-trajlg-structure-screening`; execute P1, apply the continuation gate, then P2/P3 only if eligible.
- [ ] Freeze the selected survivor and start `08-25-trajlg-formal-benchmark`.
- [ ] Integrate child reports into the parent verdict and update durable design documentation only after evidence is complete.

## Parent Validation

- Validate every task artifact with `task.py validate <task-dir>` before starting that task.
- Confirm parent/child links, all statuses, and dependency notes before each phase transition.
- Review diffs to ensure a planning-only turn changes only `.trellis/tasks/`.
- Before any training, require recorded passing outputs from the correctness suite, evaluator parity suite, manifest audit, and tiny CPU/GPU smoke checks owned by the two prerequisite children.

## Rollback Points

- Variant-graph changes and evaluator/harness changes remain separate rollback units.
- P1 is the first compute checkpoint; stop unpromising branches before P2.
- P2 freezes the survivor definition; any later architecture change invalidates P4 and returns the workstream to screening.

## Pre-Start Checks

- [ ] No blocking questions remain in any active child PRD.
- [ ] Child design documents preserve the common variant/evaluation contracts.
- [ ] Validation commands are bounded and do not launch training during implementation review.
- [ ] The user explicitly approves the latest planning summary in a subsequent message.
