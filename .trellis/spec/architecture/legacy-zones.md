# Legacy Zones — Fence Off, Don't Imitate

> Post-cleanup state (task `08-25-legacy-zones-cleanup`, commits 08a6f2c / 3715aae / eff8eee / bc56093). The bulk speaker-era deletion is DONE; what remains here are behavioral traps and refactor candidates.

---

## Cleaned (2026-08-25) — do not reintroduce

Deleted with cohort-aware reference audits + hx4 validation (82 tests green, all entrypoints compose):

- `src/data/preprocess_copy/`, `src/model/FLDNet.py.bak`, root `model_test.py` / `Conv1d_LSD_test.py`, on-disk `*.onnx` / `*.bundle` artifacts
- 111 speaker-era wrappers under `src/model/`, 60 matching `config/model/*.yaml`
- Speaker datasets in `src/data/module/`, `src/optim/loss/*` legacy losses, `optim/optimizer/{lamb,lars}.py` (+ their algo yamls)
- 12 stale `config/data/pipeline/*` variants; `config/experiment/speaker/*`; `configs/` mirror dir
- Restored after audit-gap fix: `src/optim/loss/base_classification_loss.py` (required by kept focal_loss / mask_balanced_bce)

## Remaining Traps (verified facts)

| Zone | Evidence | Rule |
|---|---|---|
| Shadowed v1 simulators | `generate_base_spec/render_spec_from_base/generate_spec` bodies at `src/data/preprocess/spec_augment.py:152-399` rebound to `_v2` at :1152-1157 | Edit only `_generate_base_spec_v2` (:865), `_render_spec_from_base_v2` (:1003), `_generate_spec_v2` (:1112) |
| `train_type: pglg_lite` no-op | no elif in `src/train.py`; `scripts/run_bi_eg_pglg_lite.sh` launches it without override → silent fall-through | Recommended fix (separate task): set `train_type: online_ger` in `config/train_pglg_lite_online.yaml`. Do not copy this value into new configs |
| Non-composable default entrypoint | `config/train.yaml` header comment; references nonexistent groups | Always launch with explicit `--config-name` |
| Manual-use top-level configs | `debug/extract/predict/tsne/specline_inference/train_mix_line_FLDNet` unreferenced by any launcher but kept deliberately | Don't treat them as dead yet; don't build on them either |

## Refactor Candidates (behavioral, NOT deletions)

- **OTA smoothing ×3**: canonical `src/model/FLDNet.py:24-127` (imported by `src/module/PGLGNet.py:11`), vectorized `FreqLineNetV3Model._equalize` (:245-264), legacy copy in `src/train.py:38-141`. Import, don't duplicate.
- **Legacy training schedules** in `src/train.py` (`mix`, `online`, `consistency_ger`, `jtc_fine_tune`, `mix_real`, `online_mixnoise`) rebuild Trainer per stage and reset optimizer/global-step. Active work uses curriculum callbacks.
- **Positional augmenter indexing**: `SpectralAugmenter.process_spec*` addresses `augmenters[0..4]` by position (`spec_augment.py:686-718`); order contract lives in `config/data/pipeline/default_serial_spec.yaml`.
- **Broken/dead utils**: `src/data/util.py:37` typo (`parentorch.mkdir`); `src/data/collating.py:106-115` raises NotImplemented.
- **Hard-coded paths** in orchestration code (`/workplace/exp_lite/...` throughout `src/train.py`; foreign path at `src/task/LineSpecDetec.py:65`); schedule branches mutate `cfg.data.dataset.*` so YAML is partially non-authoritative.
- **Whole-file config cloning**: `train_bi_eg_traj_lg.yaml` ≡ `train_bi_eg_pglg_lite_new.yaml` except the `model:` line — diff before editing forks.
- **31 held-back deletion candidates** with live references are recorded in `.trellis/tasks/(archived) 08-25-legacy-zones-cleanup/tier2-manifest.txt` for a possible follow-up pass once their referents (mostly src/-root legacy scripts like `extract_*`, `tsne.py`, `pl_minimal_*`) get their own decision.

## Rule of Thumb

Before imitating any code, check it isn't listed above or a leftover of the speaker era. Trusted exemplars live in each layer's index (`model/`, `data/`, `training/`, `engineering/`).
