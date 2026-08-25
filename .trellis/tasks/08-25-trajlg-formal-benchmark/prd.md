# TrajLG Formal Benchmark and Stress Validation

## Goal

Produce the first controlled, current-code comparison of FreqLine, BiEG, and the selected TrajLG structure across three model seeds, with efficiency and failure-mode evidence sufficient for a final keep/drop decision.

## Dependencies

- `08-25-trajlg-structure-screening` must provide an accepted survivor manifest. If it concludes `no_survivor`, this task closes without training and records that outcome.
- The accepted semantics and evaluation-harness versions used in screening are frozen for the benchmark.

## Requirements

### F1 — Formal model set and protocol

- Rerun current FreqLine, current BiEG, and exactly one frozen TrajLG survivor; do not reuse historical metrics as formal rows.
- Use semantic-v3 data seed `20260724`, the same manifest/hash, evaluator, threshold/post-processing, validation population, curriculum, optimizer policy, and artifact schema.
- Train each model with model seeds `6`, `42`, and `7777`.
- Use the 27-epoch curriculum: fixed `-20/-22/-24/-26/-28 dB` for three epochs each, then 12 mixed epochs over `[-28,-19]`.
- Do not change architecture, loss, or hyperparameters after inspecting formal results.

### F2 — Formal outcomes

- Report per-seed and aggregate mean/standard deviation for global exact and tolerant metrics, combined score, LLA, line width, per-SNR/scene behavior, weak-visible recall, reappearance recall/latency, and H0 sample FAR/components/confidence.
- Report same-hardware parameters, trainable parameters, FLOPs, peak memory, throughput, and latency with a frozen measurement procedure.
- Use same-seed paired differences for TrajLG-vs-BiEG and TrajLG-vs-FreqLine, with uncertainty across the three seeds. Do not overstate significance from `n=3`.

### F3 — Stress and mechanism validation

- Re-evaluate frozen checkpoints across the available SNR, scene/track, weak-visible, and reappearance buckets without model retuning.
- Repeat the eligible inference-mechanism probes on the formal TrajLG checkpoints to test consistency across seeds.
- Fully invalid occlusion frames remain excluded; conclusions refer only to visible/valid and post-occlusion behavior.

### F4 — Historical context and final decision

- List historical FreqLine `val_line_f1=0.9303` (model seed `7777`) in a clearly separated context table only.
- Explain any difference between that reference and the current formal FreqLine rerun using protocol/code/data provenance; never splice it into aggregate statistics.
- Produce a final retain/drop/inconclusive decision for TrajLG and a module-level evidence summary inherited from screening.

## Acceptance Criteria

- [ ] All nine planned runs complete under one frozen protocol, or every missing/invalid run has an explicit non-selective failure disposition.
- [ ] Artifact audits prove identical data/evaluator/protocol identity and separate model/data seeds.
- [ ] The report contains per-seed values, aggregate uncertainty, same-seed deltas, efficiency, subset/H0 results, and formal inference-probe consistency.
- [ ] Historical numbers are visually and semantically separated from controlled reruns.
- [ ] No claim is made about recovery inside invalid occlusion pixels or statistical certainty unsupported by three seeds.
- [ ] A final model decision and reproducible artifact index are delivered to the parent task.

## Out of Scope

- Architecture changes, hyperparameter search, selective reruns based on outcomes, DSwin, dataset regeneration, and production deployment.

## Blocking Open Questions

None. The selected survivor is intentionally supplied by the dependency rather than chosen during formal benchmarking.
