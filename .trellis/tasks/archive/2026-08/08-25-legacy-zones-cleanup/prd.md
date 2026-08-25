# Clean up legacy-zone dead files

## Goal

Delete / quarantine the dead, stale, and broken files catalogued in `.trellis/spec/architecture/legacy-zones.md`, in risk-ordered tiers, without breaking any active entrypoint (FreqLineNetV3, BiEGPGLGNetLite, BiEGTrajLGNet training + line inference).

## Scope

- Source dirs to inspect before each deletion: import graph via grep for module names; `scripts/run_*.sh` for config usage.
- Out of scope: refactors (OTA dedup, train_type branches), behavior changes, config value edits. This task deletes or relocates files only.

## Requirements — Tiered Work Plan

### Tier 1: safe deletions (zero importers, verified)
| Target | Evidence |
|---|---|
| `src/data/preprocess_copy/` (whole dir) | zero importers outside itself; its `spec_augment.py:8` imports `Augmenter` that only exists inside the copy → ImportError if ever imported |
| `src/model/FLDNet.py.bak` | backup file checked into git |
| `model_test.py` | speaker-era grab-bag; matched by `.gitignore` yet tracked |
| `Conv1d_LSD_test.py` | 0-byte file at repo root |
| Root ONNX/bundle artifacts (`*.onnx`, `*.bundle` if present) | forbidden artifacts per AGENTS.md Git notes |

Per-file pre-check: `grep -rn "<module_name>" src/ scripts/ tests/ *.py` must return no importer.

### Tier 2: verify-then-delete (referenced only by stale configs/scripts)
| Target | Pre-check required |
|---|---|
| Speaker-era `src/model/` wrappers (~95 files: ecapa_tdnn_*, pcf_tdnn_*, *_circle, conformer_*, resnet*, ...) | confirm no active config `_target_` and no src importer |
| Matching `config/model/*.yaml` (~80 files) | same |
| Speaker datasets in `src/data/module/`: wav_dataset, vox22_dataset, coral_dataset, ft_dataset, ssl_wav_dataset, multicrop_*, dummy, eval_dataset | check `config/data/dataset/*.yaml` targets |
| Legacy losses `src/optim/loss/*` (aam/circle/dino/msn/vicreg/info_nce...) + `optim/optimizer/{lamb,lars}.py` | check model wrappers' build_optimizer references |
| Speaker pipeline yamls `config/data/pipeline/{moco,speakin,sb_vox,aug_embedding_8k,...}` | check defaults lists |
| `config/experiment/speaker/*` (broken overrides) | nothing composes them |
| Root one-offs: `eval_v2.py` (near-copy of eval.py), `get_flops.py` (stale input shape), `qmf.py`, `hmm_test.py`, `curve.py`, `debug.py`, `benchmark_dl_methods.py`+sh | grep imports; confirm shell launchers unused |

### Tier 3: relocate / repair decisions (NOT silent delete)
| Target | Action to decide |
|---|---|
| `temp/claude_code_update.md` | **do not delete** — it is the BiEGTrajLGNet design doc (《基于局部—全局关系与轨迹对齐的线谱检测网络升级方案》); relocate to a proper docs location in a separate commit |
| `configs/` mirror (2 byte-identical files) | delete only after removing the "compatibility location" mentions in `AGENTS.md`/`CLAUDE.md` |
| `config/train_pglg_lite_online.yaml` | first check `scripts/run_bi_eg_pglg_lite.sh` usage; then fix `train_type` or remove |
| `config/train.yaml` broken defaults | repair defaults vs document as non-composable (decision needed) |
| Stale top-level configs (`debug.yaml`, `extract.yaml`, `predict.yaml`, `tsne.yaml`, `specline_inference.yaml`, `train_mix_line_FLDNet.yaml`) | map which are still launched by `run_*.sh` before touching |

### Explicitly NOT in this task
- `src/task/classification.py`, `Rebuild.py`, `ssl*.py`, `dino.py`, `data2vec.py`, `coral.py` — imported by `src/build.py` at module load; deleting breaks every training run.
- Legacy `train_type` branches in `src/train.py`; OTA triplication; positional augmenter indexing — refactor candidates, not deletions.
- `BiEGPGLGNetLite` — per design doc it is the strict baseline and must be preserved.

## Constraints

- One tier per commit (`chore(cleanup): drop tier-N legacy files ...`), revertible independently.
- Never mix cleanup commits with feature work.
- Full-suite validation inside container hx4 (`python -m pytest tests`) before and after each tier that touches imported code.
- Update `AGENTS.md` / `CLAUDE.md` wherever they reference removed paths.
- Do not touch uncommitted working-tree changes belonging to the BiEGTrajLGNet work stream.

## Acceptance Criteria

- [ ] Tier 1 deleted; `grep` proves no remaining importers of any deleted module
- [ ] Tier 2 deleted only after per-target reference checks pass; results recorded in implement.md
- [ ] Tier 3 items either resolved by explicit decision or left with a documented recommendation
- [ ] Active entrypoints still compose: `train_freq_line_v3.yaml`, `train_bi_eg_pglg_lite_new.yaml`, `train_bi_eg_traj_lg.yaml`, `line_inference_dirs.yaml` (hydra compose check in hx4)
- [ ] `python -m pytest tests` green in hx4 after each imported-code tier
- [ ] Docs updated where they referenced deleted paths
