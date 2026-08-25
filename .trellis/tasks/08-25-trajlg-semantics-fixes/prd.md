# TrajLG Semantic and Graph Correctness

## Goal

Make B0/A1-A5b construction-time variants causally interpretable and numerically safe before any experiment consumes GPU time.

## Background

- `src/model/BiEGTrajLGNet.py:292-325` computes `l3_aligned` but, when memory is disabled, the decoder falls back to raw L3. A1/A2 therefore lack a segmentation readout for the feature being tested.
- A training-time `disable_memory` switch also bypasses restore (`src/model/BiEGTrajLGNet.py:295-313`). This is correct for inference probing but cannot define a clean training rung when the now-unused modules remain trainable.
- Current A0 and TrajLG scaffolds differ in decoder/head/loss, confounding structural deltas.
- Shifted correlation has invalid boundary cells. All-invalid logits must not become uniform attention over replicated padding, and invalid correlation must not enter the structure encoder.

## Requirements

### S1 — Explicit construction-time variants

- Provide named B0/A1/A2/A3/A4/A5a/A5b manifests matching the parent PRD exactly.
- A1 routes a direct, non-aligned L3 temporal representation into the shared plain decoder.
- A2 differs from A1 only by correlation/alignment and routes `l3_aligned` into that same decoder location.
- A3 differs from A2 only by Memory + Restore-L3, which is the minimal Memory readout.
- A4 adds Restore-L2; A5a adds directional decoder refinement; A5b adds ThinLineHead.
- Inactive modules are not constructed or are explicitly frozen and excluded from the optimizer. Every trainable parameter must participate in the loss graph for that rung.

### S2 — Matched scaffold

- A1-A5b share local encoder, input adapter, decoder/head/loss defaults, initialization, output resizing, and supervision contracts.
- B0 remains the current-system baseline but the harness must also expose a matched scaffold control; structural claims come from adjacent A-rung deltas, not B0-vs-Full.
- Emit a variant manifest and parameter inventory so accidental differences fail validation.

### S3 — Boundary-safe correlation and alignment

- Apply the lag/offset validity mask before any structure encoder consumes correlation.
- Normalize alignment weights over valid candidates only.
- For an all-invalid location, return a documented neutral fallback with zero aligned residual contribution; never aggregate replicated padded content through a uniform softmax.
- Preserve finite outputs/gradients at every boundary and under degenerate spatial sizes.

### S4 — Mechanism diagnostics

- Report valid candidate count/mass, alignment entropy and peak offset, aligned residual magnitude, Memory token mass/competition, restore gate/scale, and active-module identity.
- Diagnostics are finite, distributed-safe, and detached from the optimization graph.
- Masked/invalid pixels are excluded from conclusions; diagnostics distinguish weak-visible frames from fully invalid occlusion.

## Acceptance Criteria

- [ ] A1 output changes when its direct L3 temporal path is perturbed; A2 output and gradients depend on `offset_logits` and aligned features.
- [ ] A1/A2 share decoder/head/loss/init and differ only in trajectory correlation/alignment parameters and operations.
- [ ] A3 has a functional Restore-L3 readout; A4 alone adds Restore-L2; A5a/A5b each add only their named decoder/head component.
- [ ] Every rung passes a trainable-parameter usage/gradient audit suitable for DDP with no unintended unused parameters.
- [ ] Boundary tests cover partial-valid and all-invalid cases and prove zero invalid attention mass, neutral fallback, finite output, and finite gradients.
- [ ] Existing inference ablations still load compatible checkpoints strictly where applicable and remain labeled as inference-only probes.
- [ ] No training run is launched by this task; completion consists of reviewed code/tests/config semantics and bounded smoke validation only.

## Out of Scope

- Metric aggregation, common runner, curriculum, formal training, and benchmark conclusions.
- DSwin/deformable offsets.
- Dataset regeneration or loss redesign.

## Blocking Open Questions

None.
