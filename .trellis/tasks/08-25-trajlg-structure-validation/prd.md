# TrajLG Structure-Validation Experiment Round

## Goal

Execute the structure-validation experiment ladder defined in `docs/design/bieg_traj_lg_upgrade_plan.md` (§12–§15): establish the BiEGPGLGNetLite A0 baseline, then answer, one module at a time, whether each TrajLG component (L3 global branch → trajectory alignment → compact memory → restore → thin-line decoder) earns its place, using short runs first and the formal curriculum only for survivors.

## Background (grounding)

- Design doc: `docs/design/bieg_traj_lg_upgrade_plan.md` — bottlenecks §0.2, modules §4–8, training §12, ablation ladder §13, inference ablation §14, metrics §15.
- Reference baselines (FreqLineNetV3 formal three-branch run 20260722, seed 6): online_ger `val_line_f1=0.9303` / `LLA=0.8992`; offline `0.8649`.
- No BiEG/TrajLG training results exist yet — **A0 must be produced by this round**.
- Implementation state: BiEGTrajLGNet + 5 blocks committed (3c52362); `inference_ablation` switches implemented; uncommitted working-tree iteration on blocks/tests belongs to the model work stream and must not be disturbed.

## Scope

- Training/eval launches inside container hx4 from `/workplace/exp_lite`, via existing entrypoints (`train_bi_eg_traj_lg.yaml`, `train_bi_eg_pglg_lite_new.yaml`) and `scripts/run_*` patterns.
- Out of scope: architecture edits beyond config-level switches already present (`inference_ablation`), loss redesign, new data pipelines.

## Experiment Matrix

### Phase P0 — infrastructure preconditions
- [ ] Commit or otherwise settle the uncommitted BiEGTrajLGNet work stream before launching formal runs (runs must be reproducible from a commit; record `git_commit.txt` per run like `run_freq_line_v3.sh` does).
- [ ] Fix `config/train_pglg_lite_online.yaml` no-op trap (`train_type: pglg_lite` has no dispatch branch) → `online_ger`, or route the launcher to a working config.
- [ ] Smoke test: 1 epoch tiny-data forward/backward for A0 and Full TrajLG in hx4 (GPU), confirming checkpoint roles + manifest writing.

### Phase P1 — 5-epoch structure signal (§12.1)
Identical budget per model: 5 epochs, fixed −20 dB fixed_scene_online_render data, same seed, same validation set.
| Run | Model | Question |
|---|---|---|
| P1-A0 | BiEGPGLGNetLite | baseline reference number |
| P1-B | TrajLG w/o memory (`inference_ablation.disable_memory=true` at train time via config equivalent, or A2 subset config) | alignment without memory |
| P1-C | TrajLG full | full stack |

Decision rule: proceed only if C > A0 and B/C ordering is interpretable; if C ≤ A0, stop and profile gradients/diagnostics before any longer run.

### Phase P2 — ablation ladder A1→A5 (§13)
One added module per run over fixed-scene-online-render: A1 (L3 temporal only) → A2 (+correlation+alignment) → A3 (+memory) → A4 (+restore L3/L2) → A5 (+thin-line refine). Each answers exactly one question (§13). Use identical seeds/epochs; report Δ vs previous rung, not just vs A0.

### Phase P3 — inference-time confirmation (§14)
On the best P2 checkpoint, sweep all `inference_ablation` switch combinations (Full / No-Alignment / No-Memory / No-Restore-L3 / No-Restore-L2 / Local-only decoder). Cross-check that inference-off deltas match the training-ladder story; mismatches indicate train/inference coupling bugs, not architecture effects.

### Phase P4 — formal curriculum (§12.2) on survivors
Short-SNR-stage curriculum (−20→mixed, 3 epochs per stage, mixed 10–15) under dynamic_online; plus an offline_preaugmented run to probe overfitting/calibration. Compare against FreqLineNetV3 three-branch numbers as the cross-generation reference (0.9303 online_ger).

## Metrics (§15)

Primary: `val_anchor_f1` (=val_line_f1), `val_robust_f1`, `val_combined_score = 0.6·anchor + 0.4·robust`. Secondary: exact-F1 vs ±1/±2-bin tolerance F1 (thin-line widening check), line-width stats, H0 false-alarm rate, per-module diagnostics already emitted (`traj/*`, `memory/*`, `restore/*`, gate states).

## Constraints

- Every run writes into `runs/trajlg_<phase>/<name>/` with `best_checkpoint.json` + `git_commit.txt`; never reuse `log/` defaults blindly.
- One variable at a time; seeds fixed (seed=6 to match the 20260722 reference set unless stated).
- GPU availability inside hx4 must be checked (`check_gpu.py`) before P1; smoke tests may share GPU 0 but formal runs take exclusive GPUs.
- Do not modify business code except the P0 config fix; anything more goes to a separate task.

## Acceptance Criteria

- [ ] P0 done: work stream committed, launcher trap fixed, smoke runs pass in hx4
- [ ] P1 produces A0/B/C numbers table with identical budgets
- [ ] P2 ladder complete with per-rung Δ and a written verdict per module (keep / drop / needs-investigation)
- [ ] P3 inference-ablation table consistent with P2 verdicts
- [ ] P4 curriculum results for surviving configuration compared against FreqLineNetV3 references
- [ ] Results summarized in this task's `research/` notes; spec updates via trellis-update-spec where conventions were learned
