# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment

- Host repository path: `/data/home/huangxian/exp_lite`
- Runtime container: `hx4`
- Container repository path: `/workplace/exp_lite`
- Prefer running validation, training, and CUDA-dependent code inside `hx4`.
- Python is provided by the container; on the host shell `python` may not be available.
- Conda environment is defined in `environment.yml` (Python 3.9, PyTorch 1.11+cu113, PyTorch Lightning 1.6.5, Hydra 1.2, torchaudio, librosa).

## Common Commands

Run these from `/workplace/exp_lite` inside `hx4` unless noted otherwise.

### Training

```bash
# Default Hydra training entrypoint
python train.py

# Use a specific active config (configs live under config/)
python train.py --config-name train_freq_line_v3
python train.py --config-name train_pglg_online
python train.py --config-name train_bi_eg_pglg_lite_new
```

Hydra writes outputs to `${oc.env:PWD}/log/...` or `runs/...` depending on the config's `hydra.run.dir`.

### Testing

```bash
# Run the whole test suite
python -m pytest tests

# Run a single test file or test function
python -m pytest tests/test_freq_line_v3.py -v
python -m pytest tests/test_freq_line_v3.py::test_focal_forward_backward_is_finite_for_zero_and_one_targets -v
```

### Validation / Quick Checks

```bash
# Python syntax check (works without GPU)
python -m py_compile <file.py>

# GPU availability check
python check_gpu.py

# Minimal shape/sanity checks for a model config should be run inside hx4
python -c "from src.module.FreqLineNetV3 import FreqLineNetV3; ..."
```

### Inference

```bash
# FLDNet .wav inference (standalone, no Hydra)
python main_wav.py \
  --checkpoint <path/to/checkpoint.ckpt> \
  --output-dir <out/dir> \
  --wav-path <file.wav> \
  --freq-num 256 --segment-length 256

# Batch inference over a directory or list
python line_inference_wav.py --config-name line_inference_dirs
python line_inference_dirs.py --config-name line_inference_dirs
```

### Utility Scripts

- `scripts/train_bi_eg_pglg_lite_new.py` — standalone training script for BiEGPGLGNetLite experiments.
- `scripts/generate_offline_h0.py` — generate H0 (noise-only) manifests for FreqLineNetV3 offline training.
- `scripts/visualize_line_track_types.py` — visualize simulated line track variations.
- `scripts/audit_line_branch_semantics.py` — branch/behavior audit helper for line modules.
- `get_flops.py`, `model_test.py`, `eval.py`, `eval_v2.py`, `eval_sr.py` — model profiling and evaluation helpers.

## High-Level Architecture

This is a PyTorch Lightning + Hydra project for spectrogram-based narrowband line detection. It has gone through several model generations; the currently active ones are **FreqLineNetV3**, **PGLGNet / BiEGPGLGNetLite**, and the legacy **FLDNet**.

### Layout

- `config/` — active Hydra configs. Top-level files are training/inference entrypoints; subdirectories group `data/`, `model/`, `optim/`, `trainer/`, `callback/`.
- `src/module/` — neural-network building blocks and standalone module definitions (e.g. `FreqLineNetV3.py`, `PGLGNet.py`, `FLDNet.py`, `blocks/`).
- `src/module/blocks/` — newer PG-LGNet / BiEGPGLGNetLite submodules: `ridge_encoder.py`, `evidence_temporal_mixer.py`, `evidence_bounded_residual.py`, `line_interaction_decoder.py`, `line_reasoner.py`, `plain_unet_decoder.py`, `line_heads.py`.
- `src/model/` — Lightning-compatible wrappers that hold a `*ModelConfig` dataclass and implement `forward_train` / `forward_val` / `forward_inference`.
- `src/task/` — PyTorch Lightning task wrappers. `LineSpecDetecTask` is the main segmentation task; it calls the model's `forward_train` and `forward_val` and computes losses/metrics.
- `src/data/` — dataset modules (`module/`), preprocessing (`preprocess/`), collators, batch types, and data-module setup.
- `src/loss/` — loss implementations. `pglg_loss.py`, `bi_eg_pglg_loss.py`, `freq_line_false_alarm_loss.py`, and `line_target_utils.py` are the active ones.
- `src/pipeline/` — training pipeline controllers such as `hard_sample_controller.py`.
- `src/callbacks/` — Lightning callbacks including `freq_line_curriculum.py`, `freq_line_checkpoint.py`, and `new_simulation_curriculum.py`.
- `src/metrics/` — evaluation metrics including `freq_line_diagnostics.py`.
- `train.py` — thin Hydra entrypoint that registers OmegaConf resolvers (`path`, `sum`, `axb`) and delegates to `src/train.py`.

### Build Flow

`src/build.py` wires everything together:

1. `build_dataset(cfg)` imports the configured dataset class, builds its config, and calls `.setup()`.
2. `build_model(cfg)` instantiates the model config and calls `ModelClass.build(model_cfg, checkpoint, offset)`.
3. `build_task(cfg)` creates `LineSpecDetecTask` (or `ClassificationTask`, etc.) with model + optimizer + scheduler.
4. `build_trainer(cfg)` creates Lightning `Trainer` with DDP strategy and the configured callbacks.

`src/train.py` orchestrates the different `train_type` schedules (`freq_line_v3`, `online_ger`, `offline`, `mix`, `consistency_ger`, etc.).

### Model Generations

#### FreqLineNetV3

Configured by `config/model/FreqLineNetV3.yaml` and trained with `config/train_freq_line_v3.yaml`.

```text
Input [B, 1, T, F]
→ OTA equalization / raw_plus_equalized adapter
→ Local ridge encoder (narrowband convs, local contrast)
→ Global temporal transformer stages
→ Interaction module (ridge-guided, difference-gated)
→ Plain U-Net decoder
→ Segmentation head → logits
```

- Input shape is normally `[B, 1, 256, 256]` (time × frequency).
- `forward()` returns logits by default; the dict contains at least `seg`.
- Losses consume logits; do not apply sigmoid inside segmentation heads.
- Training uses a curriculum: fixed-SNR stages (`snrs: [20, 22, 24, 26, 28]`, 10 epochs each) followed by a mixed-SNR stage. `FreqLineCurriculumCallback` swaps data/loss state at epoch boundaries without resetting optimizer/scheduler/global step.
- Supports robust validation (`robust_validation`) and offline H0 samples (`offline_h0_enabled`, `offline_h0_ratio`).
- Checkpoint callbacks write `best_anchor`, `best_robust`, `best_combined`, and `last` via `FreqLineModelCheckpoint`.

#### PGLGNet / BiEGPGLGNetLite

Configured by `config/model/PGLGNet.yaml` / `config/train_pglg_online.yaml`.

```text
PhysicsInputAdapter
→ NarrowbandRidgeEncoder (NRE)
→ LineIdentityReasoner / ShortLongTemporalMixer (LISR/ShortLong)
→ LineAwareCrossInteractionDecoder (LCID)
→ PGLGHeads (segmentation, centerline, ridge auxiliary, optional affinity)
```

- `forward()` returns a dictionary of logits; at minimum it contains `seg`.
- Legacy compatibility methods: `forward_train`, `forward_val`, `forward_pair`, `forward_inference`, `forward_inference_x`.
- The model internally normalizes input to `[B, C, T, F]`.
- Add new PG-LGNet submodules under `src/module/blocks/` unless there is a strong reason to share them more broadly.
- BiEGPGLGNetLite uses `NewSimulationCurriculumCallback` for the new simulation data root and replaces the generic `ModelCheckpoint` with role-specific checkpoints (`anchor`, `robust`, `combined`).

#### FLDNet

Legacy inference-oriented model in `src/module/FLDNet.py` and `src/model/FLDNet.py`. `main_wav.py` provides a standalone inference wrapper that loads checkpoints directly without Hydra.

### Data Flow

- Spectrograms are Kaldi-style magnitude spectrograms with 1 Hz/bin and 1 s/frame (no overlap), produced by `torchaudio.compliance.kaldi.spectrogram`.
- OTA smoothing / background compensation (`extract_compensated_spectrum`) removes the continuous-spectrum background before the model sees the input.
- Simulated datasets (`simulate_line_dataset.py`, `fixed_scene_online_dataset.py`) generate line samples online with configurable SNR, intermittency, frequency shift, time masking, and jitter.
- H0 (noise-only) samples are either generated online (`allow_noise_only`, `h0_ratio`) or supplied by explicit manifests for offline training (`offline_h0_ground_truths`).

### Losses

- `FreqLineNetV3` uses an asymmetric focal primary loss plus optional local-structure loss, frequency-ring loss, hard-negative mining, H0 false-alarm loss, and gate regularization.
- `PGLGNet` uses multi-task losses in `PGLGLoss` / `BiEGPGLGLoss`: segmentation, centerline, distance transform, false-positive, ridge auxiliary, and optional affinity.

## Important Conventions

- Do not apply sigmoid inside segmentation heads; losses and metrics consume raw logits.
- For FreqLineNetV3 curriculum training, DDP must use `find_unused_parameters=True` because `requires_grad` changes at the fixed-SNR → mixed stage boundary. `build_trainer` forces this when the curriculum is enabled.
- `save_best_manifest: true` writes a JSON manifest (`best_checkpoint.json`) with the best checkpoint path, score, monitor, and config path.
- Host-side paths in configs are often hard-coded to `/workplace/exp_lite/...`; when running on the host instead of `hx4`, update paths or run inside the container.

## Git Notes

- Keep generated data, checkpoints, ONNX files, bundle files, and large artifacts out of Git history.
- This repository previously had large data/model artifacts removed from history; avoid reintroducing them.
- `data/`, `log/`, `runs/`, `outputs/`, `result/`, `png/`, `lightning_logs/`, `__pycache__/`, `.pytest_cache/`, and `*.onnx`, `*.bundle` are generally not meant to be committed.
