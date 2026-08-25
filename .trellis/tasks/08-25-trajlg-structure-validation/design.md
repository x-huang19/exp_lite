# Design — TrajLG Structure-Validation Program

## Workstream Architecture

The parent task owns the experiment contract and final synthesis. Four child tasks own mutually reviewable deliverables:

1. `08-25-trajlg-semantics-fixes` — make graph variants and boundary behavior correct.
2. `08-25-trajlg-evaluation-harness` — make metrics, protocol, and provenance comparable.
3. `08-25-trajlg-structure-screening` — execute P1/P2/P3 after children 1 and 2 pass.
4. `08-25-trajlg-formal-benchmark` — execute P4 after a survivor is selected.

Children 1 and 2 may be implemented independently. Child 3 depends on both. Child 4 depends on child 3. The parent is coordination-only and is not the target for source-code implementation.

## Cross-Child Contracts

### Variant contract

Every controlled rung resolves to an explicit construction-time manifest containing active modules, trainable parameter names/count, decoder/head/loss identity, initialization policy, and predecessor rung. Inference ablation is stored separately so a checkpoint probe cannot be mistaken for a training variant.

### Evaluation contract

The evaluator consumes logits/probabilities, target, `valid_mask`, H0 identity, SNR, scene/track metadata, and threshold policy. It returns mergeable integer counts plus derived scalar metrics. Distributed aggregation sums counts first and derives ratios once globally.

### Experiment identity

An experiment key is `(model_variant, model_seed, data_manifest_hash, data_seed, protocol_version, evaluator_version, code_state)`. Repeated keys must not overwrite prior outputs. Historical runs without the full key are references only.

### Result contract

Each rung produces a machine-readable summary and a short decision record with predecessor delta, uncertainty, curve slope, weak-visible/reappearance behavior, H0 guardrails, mechanism diagnostics, and verdict.

## Dependency and Promotion Flow

`Semantics fixes + Evaluation harness -> P1 screen -> P2 complete ladder -> P3 mechanism probe -> P4 formal benchmark`

Promotion is based on paired predecessor deltas. A4 may be included in the initial screen to test the integrated restoration path, but it cannot prove the individual Memory or L2 restore contributions; those require A3 in P2.

## Compatibility and Migration

- Preserve existing model names and historical logs. Add explicit variant/protocol identifiers rather than silently changing their meaning.
- Keep inference-ablation checkpoint loading strict where architectures match. Construction-time variants may require variant-specific state validation.
- The common evaluator may provide compatibility aliases for existing dashboard keys, but the authoritative metrics are the new globally accumulated fields.

## Operational and Rollback Considerations

- No training begins until the correctness and harness acceptance suites pass in hx4.
- Each implementation child should be independently revertible. Do not combine correctness changes with experiment results in one acceptance decision.
- Preserve all run artifacts; a failed promotion ends further compute for that branch but does not delete evidence.
