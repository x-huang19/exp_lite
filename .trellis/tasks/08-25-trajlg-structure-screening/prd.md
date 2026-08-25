# TrajLG Controlled Structure Screening

## Goal

Use short, matched experiments to decide which TrajLG mechanisms deserve formal multi-seed training, with adjacent-rung deltas rather than a confounded Full-vs-baseline comparison.

## Dependencies

- `08-25-trajlg-semantics-fixes` must be complete, including graph, boundary, and gradient acceptance.
- `08-25-trajlg-evaluation-harness` must be complete, including cross-model parity and dry-run protocol identity.
- The semantic-v3 manifest audit and variant/protocol manifests must be frozen before the first launch.

## Requirements

### X1 — P1 integrated signal screen

- Run B0, A1, A2, and A4 for five epochs with model seed `7777`, fixed-scene online rendering at `-20 dB`, identical train/validation populations, optimizer/budget, evaluator, threshold, and artifact schema.
- B0 is the current-system reference. A1/A2 test the matched direct-vs-aligned L3 path. A4 is an integrated-stack signal only and cannot prove the individual Memory/Restore components.
- Decide continuation from the five-epoch endpoint, recent learning-curve slope, exact/tolerant gap, weak-visible/reappearance subsets, H0 guardrails, and mechanism diagnostics.
- Allow one two-to-three-epoch extension only when the endpoint is ambiguous but the preregistered primary curve is still rising and no H0/mechanism guardrail has failed. Preserve the original endpoint and record the extension reason before it runs.

### X2 — P2 causal completion

- If P1 supports trajectory continuation, run A3 so `A3-A2` measures Memory + its minimal Restore-L3 readout and `A4-A3` measures Restore-L2.
- If A4 remains eligible, run A5a then A5b so each decoder/head addition has one predecessor.
- Reuse the exact P1 protocol and seed for causal screening. Do not tune a rung independently.

### X3 — P3 inference mechanism probe

- Select the best eligible P2 checkpoint using the frozen primary decision rule.
- Evaluate Full, No-Alignment, No-Memory, No-Restore-L3, No-Restore-L2, and Local-only decoder probes when the switch is semantically valid for that checkpoint.
- Treat disagreement with training ablations as evidence of train/inference coupling or compensation, not as permission to rewrite the training result.

### X4 — Decision rules

- `A2-A1`: trajectory-alignment verdict.
- `A3-A2`: Memory verdict, led by weak-visible and reappearance recall/latency.
- `A4-A3`: Restore-L2 verdict.
- `A5a-A4` and `A5b-A5a`: exactness/continuity verdict, with tolerant F1 and predicted width used to detect widening.
- Promote only positive primary endpoint deltas with non-negative supporting subset behavior, no statistically clear H0 degradation under paired bootstrap intervals, and diagnostics consistent with the claimed mechanism.
- Otherwise mark the component `drop` or `inconclusive`; never silently retune or add epochs.

## Acceptance Criteria

- [ ] Every launched run passes preflight identity checks and writes complete provenance/checkpoint/raw-count artifacts.
- [ ] P1 has a four-row result table, original five-epoch endpoints, slopes, subset/H0/diagnostic summaries, and an explicit continue/stop decision.
- [ ] Any extension was preregistered before launch, bounded to two-to-three epochs, and reported separately.
- [ ] P2 reports every eligible adjacent-rung delta and a keep/drop/inconclusive verdict; skipped rungs include the triggering gate.
- [ ] P3 reports inference deltas and consistency with P2 without substituting them for training evidence.
- [ ] One exact survivor manifest, or an explicit no-survivor conclusion, is handed to the formal-benchmark task.

## Out of Scope

- Architecture/evaluator fixes, formal three-seed claims, DSwin, loss tuning, broad hyperparameter search, or dataset regeneration.

## Blocking Open Questions

None.
