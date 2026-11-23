# Callbacks, Checkpoints & DDP

> Epoch-boundary curriculum mutation, role checkpoints, best-manifest JSON, and the DDP coupling that forces `find_unused_parameters`. Evidence: `src/callbacks/*`, `src/build.py`, `src/train.py`.

---

## 1. Curriculum Callbacks (the active pattern)

Two live implementations; both mutate state at epoch boundaries and **never** rebuild trainer/optimizer/scheduler or reset global step:

- **FreqLineCurriculumCallback** (`src/callbacks/freq_line_curriculum.py`): plan from `cfg.curriculum`; fixed-SNR stages (SNRs [20..28] × 10 epochs) + mixed stage. At stage change it writes `dataset_cfg.{num_lines_type, snr, random_snr, intermittency_on_prob, jitter_prob}` (:250-254), swaps offline H0 manifests when applicable (:255-269), then calls `datamodule.setup("fit")` + `trainer.reset_train_dataloader()` (:271-274). Mixed stage overrides LR in-place on every param group + scheduler `base_lrs` with post-write verification raising RuntimeError on mismatch (:139-188), optionally freezes CLGI gammas / first stages via `requires_grad=False` (:204-217). Writes `curriculum_state.json` every epoch (:288-303).
- **NewSimulationCurriculumCallback** (`src/callbacks/new_simulation_curriculum.py`): attached only when top-level `new_data_root` is set AND the model target contains BiEGPGLGNetLite/BiEGTrajLGNet (`src/build.py:128-141`). Online branches mutate dataset cfg in place; the offline branch replaces `datalist` in place via stratified H0/H1 subsets (:106-141). Always syncs `dataset.set_epoch(epoch)` first (:52-70).

If you need stage-wise behavior changes, extend one of these callbacks — do not reintroduce per-stage Trainer rebuilding (legacy loops like `mix`, `online`, `consistency_ger` in `src/train.py:321-766` are fenced off).

## 2. Checkpoint Sets (model-family-specific)

Wired in `build_trainer` (`src/build.py:126-192`):

- **BiEG models**: generic ModelCheckpoint is *removed* ("Keeping both creates duplicate state keys", :143-146) and replaced by plain `ModelCheckpoint`s: `best_anchor-{epoch}-{val_anchor_f1}` always; +`best_robust`(val_robust_f1) and `best_combined`(val_combined_score) when `robust_validation`; plus a last-only checkpoint.
- **FreqLineNetV3**: three `FreqLineModelCheckpoint`s (anchor/robust/combined) are added *on top of* the legacy generic checkpoint callback (:176-192).
- `FreqLineModelCheckpoint` suffixes Lightning's `state_key` with `-freq-line-{role}` so same-monitor callbacks restore independently under Lightning 1.6 (`src/callbacks/freq_line_checkpoint.py:8-26`).
- `save_best_manifest: true` → after fit, a JSON manifest (`best_checkpoint.json`) with best path/score/monitor plus per-role paths; raises instead of guessing when no best path exists (`src/train.py:161-222`).

When adding a model family, explicitly choose which checkpoint set applies — silent fallback is not acceptable here.

## 3. DDP Coupling

- DDPStrategy is always used; backend overridable via `cfg.ddp_backend` or env `LINE_DDP_BACKEND` (`src/build.py:211-216`).
- `find_unused_parameters=True` is **forced** for FreqLineNetV3 under `train_type ∈ (online_ger, offline)` with curriculum enabled, overriding even explicit `false` configs (:201-210). Reason: the curriculum flips `requires_grad` at the fixed-SNR → mixed boundary. If your model changes `requires_grad` mid-training, follow this pattern and document it.

## 4. Output Artifacts

- Resolved config saved as `config_final.yaml` into `trainer.logger.log_dir` on rank zero by `fit_and_save` (`src/train.py:225-237`).
- Curriculum artifacts land under `<state_dir>/eval/<stage>/` (role ckpts, metrics.json/csv, per-sample CSVs scraped from task attributes `_freq_val_sample_rows` / `_freq_robust_sample_rows`, :305-398).
- Generated data/checkpoints/logs stay out of Git (see `.trellis/spec/engineering/repo-hygiene.md`).

## Matched A2 readout recovery

- Formal v4/readout training explicitly disables full-time `detect_anomaly`; startup health checks remain. Anomaly stack extraction on NFS source paths can dominate step time.
- `scripts/trajectory_readout_train.py --resume-attempt` is a scoped continuation of the fixed 27-epoch cohort, not a general relaunch command. It requires the old process to have exited and pins the checkpoint, config, data manifest and frozen source.
- `ReadoutRunAudit` checks restored model, optimizer, scheduler, scaler, epoch and step before updates. A legacy checkpoint without RNG requires explicit `legacy_rng_free=True` backed by the actual fixed-size A2 and local-stream v4 data contract; never use that flag to ignore unknown stochastic state. New checkpoints retain `readout_rng_state`.
- Preserve complete epoch progress and the sampler's seed/epoch. Keep old configs/logs and document any unsaved tail rollback. Use the exact formal checkpoint directory; CPU test checkpoints belong outside active run roots.
- Boundary regression: `tests/test_readout_resume.py` compares uninterrupted vs resumed tiny Lightning training, state and sample order. Cohort evidence and operational constraints are in `.trellis/tasks/archive/2026-11/10-23-trajectory-feasibility/RUNTIME_REPAIR.md`.
