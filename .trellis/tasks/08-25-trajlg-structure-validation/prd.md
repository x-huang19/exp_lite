# TrajLG Structure-Validation Program

## Goal

Determine, with controlled and reproducible evidence, which TrajLG components improve weak-line segmentation over the current BiEG baseline and why. The program must first make every ablation causally interpretable, then screen the structure, and only then run a formal benchmark.

## Confirmed Facts

- The intended causal chain remains **Local -> Trajectory -> Memory -> Restore -> Decoder**.
- The current working tree already makes correlation temperature effective, uses `offset_logits` for alignment, bypasses restore when memory is disabled, bounds positive residual/restore scales, and gives memory tokens competitive mass. These changes are not formal evidence until the graph and evaluator blockers below are resolved.
- In `src/model/BiEGTrajLGNet.py:292-325`, `l3_aligned` reaches the decoder only through Memory/Restore. With memory disabled, alignment has no segmentation readout; an A1/A2 comparison would therefore be invalid and may expose unused DDP parameters.
- Current A0 and TrajLG do not share the same decoder/head/loss scaffold, so a direct Full-vs-A0 delta is confounded.
- Correlation boundary validity is not safely normalized for all-invalid lag/offset locations, and invalid raw correlation can reach the structure encoder.
- The BiEG metric path averages per-sample precision/recall (`src/task/LineSpecDetec.py:558-586`) while the richer FreqLine path aggregates counts and emits tolerance diagnostics (`src/task/LineSpecDetec.py:396-432`). Existing numbers are not automatically comparable.
- `_uses_new_bi_eg_curriculum` selects only `BiEGTrajLGNet` (`src/train.py:21-27`), while the current BiEG baseline has a separate direct trainer. There is no single formal runner for both.
- `NewSimulationCurriculumCallback` implements fixed SNR stages followed by a mixed range (`src/callbacks/new_simulation_curriculum.py:30-37,85-103`); it does not currently express the previously described expanding-range curriculum.
- The semantic-v3 dataset manifest in hx4 is `/data/gpfs/panguanglin/cds/huangxian/freq_line_new_0724/dataset_manifest.json`: format v3, data seed `20260724`, config-hash prefix `d99550`, 600 validation samples per SNR plus 600 H0 samples, with track metadata. Its `generator_commit` is `unknown`.
- The historical FreqLine `val_line_f1=0.9303` run used model seed `7777`, not seed 6. It is a historical reference only, not a controlled baseline for this program.
- Occluded pixels are invalid for supervision. The program can evaluate weak-visible behavior and post-occlusion reappearance, but must not claim recovery inside truly occluded frames.
- Current parameter counts are A0 `12,566,671` and Full `13,057,974` (`+3.91%`); they must be remeasured by the common harness after graph changes.

## Requirements

### R1 — Make the structure ladder causal

Use one shared local encoder, plain decoder, segmentation head, loss, initialization policy, input pipeline, and budget for the controlled rungs:

| Rung | Definition | Causal question |
|---|---|---|
| B0 | Current BiEG baseline, rerun under the common protocol | Current-system reference |
| A1 | Matched scaffold with direct L3 temporal feature readout | Does the matched L3 path help? |
| A2 | A1 + correlation and alignment | Does trajectory alignment help? |
| A3 | A2 + Memory + Restore-L3 | Does memory help when it has a minimal decoder readout? |
| A4 | A3 + Restore-L2 | Does fine-scale restore add value? |
| A5a | A4 + directional decoder refinement | Does directional decoding close structure gaps? |
| A5b | A5a + ThinLineHead | Does the thin-line head improve exactness without widening? |

Construction-time experiment variants must omit or freeze inactive branches; inference switches remain checkpoint-mechanism probes, not training-ladder definitions.

### R2 — Use one evaluator and experiment identity

- All variants and baselines use global micro count accumulation for exact precision/recall/F1.
- Emit exact, +/-1-bin, and +/-2-bin metrics; line-width statistics; sample-level H0 false-alarm rate, false connected-component count, and confidence summaries; SNR and scene/track buckets; weak-visible recall; post-occlusion reappearance recall and latency; LLA; and mechanism diagnostics.
- Persist model seed and data seed separately. The primary dataset identity is semantic-v3 seed `20260724`; model seeds are declared by the experiment protocol.
- Every run records resolved config, dataset manifest/hash, code commit or dirty-tree fingerprint, parameter/FLOP/latency/memory measurements, checkpoint manifest, and evaluator version.
- FreqLine, BiEG, and TrajLG must use the same validation population, post-processing, threshold policy, and aggregation logic for formal comparison.

### R3 — Gate experiments by dependencies and paired deltas

- P1 screens B0/A1/A2/A4 for five epochs after R1 and R2 pass. Use endpoint, learning-curve slope, weak-visible/reappearance subsets, and H0 guardrails; do not use `Full > A0` as the mechanism test.
- A rising but ambiguous five-epoch result may receive one predeclared two-to-three-epoch extension. All other extensions require a new decision record.
- P2 completes A3/A5a/A5b only when P1 supports continuing.
- P3 applies inference switches only to the best eligible checkpoint as a mechanism consistency check; it cannot replace training ablations.
- P4 reruns current FreqLine, current BiEG, and the selected TrajLG survivor on semantic-v3 with three declared model seeds and the common evaluator.

### R4 — Predeclared decisions

- `A2 - A1` is the trajectory-alignment proof.
- `A3 - A2` is the Memory + required Restore-L3 readout proof, led by weak-visible and reappearance outcomes; it does not claim an isolated no-readout Memory effect.
- `A4 - A3` is the Restore-L2 proof.
- `A5a - A4` and `A5b - A5a` are judged on exact-vs-tolerant gaps and line width, with H0 no-harm guardrails.
- A component is retained only when its paired delta is positive and mechanism diagnostics agree with the claimed behavior; conflicting results are reported as inconclusive, not promoted.

## Acceptance Criteria

- [ ] All four child tasks have converged PRD/design/implement artifacts and explicit dependencies.
- [ ] Semantic/graph correctness and evaluator/harness tasks pass before any screening task is started.
- [ ] P1/P2 report paired deltas, learning curves, subset metrics, H0 guardrails, and a keep/drop/inconclusive verdict for each eligible component.
- [ ] P3 reports whether inference-time removal agrees with the training-ladder mechanism story.
- [ ] P4 reports the three models under one dataset/evaluator/protocol across three model seeds, including efficiency and uncertainty.
- [ ] Final conclusions distinguish historical reference numbers from controlled reruns and make no unsupported claim about masked occlusion frames.

## Out of Scope

- Starting tasks, modifying product code/config/tests, or launching training in this planning round.
- DSwin/deformable sampling in the current ladder. It may become a separate task only if `A2 - A1` is positive and alignment diagnostics are credible.
- Using the historical `0.9303` number as a formal comparator.
- Loss redesign or dataset regeneration unless a separate review proves the common protocol cannot be made valid without it.

## Risks and Deferred Items

- The semantic-v3 manifest cannot fully prove generator provenance because `generator_commit` is unknown; retain the manifest hash and environment fingerprint as the available evidence.
- Short-run rankings may be unstable. The bounded extension rule limits selective continuation but does not eliminate this risk.
- If future DSwin work is authorized, start from fixed lags/base offsets and learn only fractional `Delta f` bounded to +/-0.5 L3 cell.

## Blocking Open Questions

None. Implementation still requires explicit approval of this final planning summary.
