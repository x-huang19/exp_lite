# Design — TrajLG Controlled Structure Screening

## Experiment Units

Each run consumes a frozen variant manifest and protocol manifest from the prerequisite tasks. A launch preflight compares decoder/head/loss/init, dataset hash, model seed, evaluator version, optimizer, epoch budget, and validation identity. A mismatch aborts rather than producing a non-comparable row.

## Phase Design

### P1

B0/A1/A2/A4 provide a cheap current baseline, the direct alignment contrast, and an integrated-stack signal. A4 is deliberately labeled non-factorial at this phase; its Memory and L2 restore contributions remain unresolved until A3 exists.

### P2

Complete only the missing adjacent contrasts required by the promotion path: A3, then A5a/A5b when eligible. Reuse frozen budgets to prevent adaptive tuning from becoming a hidden variable.

### P3

Run inference probes on one frozen checkpoint and evaluator. Probe output includes the active switch set and strict-load result. Compare direction/magnitude with P2 but keep the evidence classes separate.

## Analysis Contract

- Primary values are global micro exact F1 and the frozen combined anchor/robust score.
- Supporting values include tolerant F1, width, per-SNR/scene metrics, weak-visible and reappearance metrics, H0 sample FAR/components/confidence, and mechanism diagnostics.
- Paired bootstrap resamples validation samples using stored additive per-sample states; intervals are descriptive screening evidence, not a substitute for formal seed variation.
- Learning-curve slope uses the same declared final-window calculation for all rungs.

## Outputs

- `preflight.json`, resolved configs/manifests, stage trace, and checkpoint manifest per run;
- `p1_summary` and `p2_ladder_summary` with raw endpoints and paired deltas;
- one decision record per contrast;
- `p3_inference_ablation_summary`;
- `survivor_manifest` or `no_survivor` record.

## Failure Handling

Infrastructure-invalid runs are rerun under the identical frozen protocol and labeled invalid. Model-negative runs are not rerun. If a prerequisite contract changes, invalidate all downstream rows and return to preflight.
