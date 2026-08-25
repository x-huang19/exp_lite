# Architecture Overview

> Evidence-backed map of layers, generations, and contracts. Every rule cites a real file.

---

## Layer Map & Ownership

| Directory | Owns | Reference |
|---|---|---|
| `src/model/` | Lightning-compatible **training wrappers**: `*Config` dataclass + loss construction + `forward_train/forward_val/forward_pair/forward_inference` + static `.build()` | `src/model/FreqLineNetV3.py`, `src/model/BiEGTrajLGNet.py` |
| `src/module/` | Pure `nn.Module` networks — no Lightning, no training loop | `src/module/FreqLineNetV3.py`, `src/module/PGLGNet.py`, `src/module/FLDNet.py` |
| `src/module/blocks/` | New-generation reusable submodules (snake_case files, re-exported in `__init__.py`) | `src/module/blocks/ridge_encoder.py`, `trajectory_correlation.py` |
| `src/task/` | Lightning tasks; `LineSpecDetecTask` is the active line-detection task | `src/task/LineSpecDetec.py`, `src/task/base.py` |
| `src/build.py` | All Hydra→object wiring: `build_dataset / build_model / build_optimizer / build_task / build_callback / build_trainer` | `src/build.py` |
| `src/train.py` | `train_type` schedule orchestration only (no model code) | branches at :311–766 |
| `src/data/`, `src/loss/`, `src/callbacks/`, `src/metrics/`, `src/pipeline/`, `src/optim/` | Domain packages, see their layer specs | `.trellis/spec/data/`, `.trellis/spec/training/` |

**Import direction (the one real rule):** `model → {module, module.blocks, loss, metrics}`; blocks import only torch + sibling blocks. Tasks reach models only through build wiring.

Known violation to not imitate: `src/module/PGLGNet.py:11` imports `extract_compensated_spectrum` from `src.model.FLDNet` (module→model). Canonical OTA source is `src/model/FLDNet.py:24-127`; see [Legacy Zones](./legacy-zones.md) for the duplication story.

## Active Model Generations

1. **FreqLineNetV3** — `config/model/FreqLineNetV3.yaml` + `config/train_freq_line_v3.yaml`. Curriculum via `FreqLineCurriculumCallback`.
2. **PGLGNet / BiEGPGLGNetLite / BiEGTrajLGNet** — `config/model/PGLGNet.yaml`, `bi_eg_pglg_lite.yaml`, `bi_eg_traj_lg.yaml`; trained by `train_pglg_online.yaml` / `train_bi_eg_pglg_lite_new.yaml` / `train_bi_eg_traj_lg.yaml`. BiEG models share task wiring through the `is_bi_eg_pglg_lite = True` flag (`src/model/BiEGTrajLGNet.py`, "Reuse BiEG task / build wiring").
3. **FLDNet** (legacy) — standalone inference only (`main_wav.py`, no Hydra).

~95 speaker-recognition wrappers under `src/model/` (ecapa_tdnn_*, pcf_tdnn_*, *_circle) are dead weight from a previous project era. Do not copy them; see [Legacy Zones](./legacy-zones.md).

## Build Flow (what happens on `python train.py --config-name X`)

1. `train.py` registers OmegaConf resolvers (`path`, `sum`, `axb`) then delegates to `src/train.py::train`.
2. `build_trainer(cfg)` assembles callbacks/DDP (`src/build.py:126-220`).
3. `build_task(cfg)` → `build_model` + `build_optimizer` + string-keyed task dispatch (`cfg.task ∈ {classification, Rebuild, LineSpecDetec, ssl_line_detection}`, else `ValueError`, `src/build.py:109-124`).
4. `src/train.py` dispatches on `cfg.train_type` (if/elif chain); FreqLineNetV3 curriculum runs under `train_type ∈ (online_ger, offline)` when the model target matches `_is_freq_line_v3(cfg)` — the literal `train_type=freq_line_v3` branch is a plain single fit with **no** curriculum.
5. `fit_and_save` fits, writes `config_final.yaml`, and optionally the best-checkpoint JSON manifest (`save_best_manifest`, `src/train.py:161-237`).

## Core Contracts

- **Config-class surgery**: `_target_` always points at a `*Config` dataclass; `build_model`/`build_dataset` derive the runtime class by stripping the suffix (`name[:-6]`) inside the same module — `src/build.py:47-49,63-64`. A Config class whose name doesn't end in exactly `Config` breaks here silently-ish.
- **Model build**: `ModelClass.build(model_cfg, cfg.checkpoint, offset=cfg.spk_offset)` — `src/build.py:66-70`. Checkpoint loading is lenient (`strict=False`, prefix-cleaned, logged): `src/model/FreqLineNetV3.py:610-644`.
- **Task↔model interface**: `forward_train(...) -> (aux_loss, total_loss)`; `forward_val(...) -> (aux, total, pred_prob, target, logits)` (4-tuple on older paths). The task detects model families by duck-typed flags (`getattr(model, "is_freq_line_v3", False)`, `is_bi_eg_pglg_lite`), not interfaces — `src/task/LineSpecDetec.py:66-68`.
- **Diagnostics side-channel**: models stash detached dicts on `self.last_loss_logs` / `self.last_batch_diagnostics` after each forward; the task reads them with `getattr(self.model, "last_loss_logs", {})` for per-step logging.
- **forward() returns logits dict with mandatory `"seg"`** (PGLG family; enforced by `PGLGHeads.forward` starting the dict with seg, `src/module/blocks/line_heads.py:43-45`). Exceptions are generation-specific legacy: module-level `FreqLineNetV3.forward` returns a bare tensor; `FLDNetModel.forward` returns sigmoid probabilities.
