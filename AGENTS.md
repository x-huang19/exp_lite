# Repository Guidelines

## Environment

- Host repository: `/data/home/huangxian/exp_lite`
- Runtime container: `hx4`
- Container repository path: `/workplace/exp_lite`
- Prefer running validation inside `hx4` when CUDA or project dependencies are needed.

## Project Layout

- `src/module/`: neural network building blocks and task-specific modules.
- `src/model/`: legacy model wrappers used by existing experiments.
- `src/task/`: PyTorch Lightning task wrappers. `LineSpecDetecTask` calls model-level `forward_train` and `forward_val`.
- `src/data/`: data modules, collators, and preprocessing.
- `src/optim/`: optimizers, schedules, and older losses.
- `src/loss/`: new PG-LGNet multi-task losses.
- `src/pipeline/`: training pipeline controllers such as hard sample generation.
- `config/`: active Hydra configs used by `train.py`.
- `configs/`: compatibility location for documentation-style configs.

## Commands

- Syntax check: `python -m py_compile <file.py>`
- PG-LGNet config build/shape check should be run in `hx4` from `/workplace/exp_lite`.
- Current Hydra entrypoint: `python train.py --config-name train_pglg_online`

## PG-LGNet Conventions

- `PGLGNet` is configured by `config/model/PGLGNet.yaml`.
- `forward()` returns a dictionary of logits by default. At minimum it contains `seg`.
- Legacy training compatibility is preserved through `forward_train`, `forward_val`, `forward_pair`, `forward_inference`, and `forward_inference_x`.
- The model internally normalizes input to `[B, C, T, F]`.
- Do not apply sigmoid inside segmentation heads; losses consume logits.
- Add new PG-LGNet submodules under `src/module/blocks/` unless there is a strong reason to share them more broadly.

## Git Notes

- Keep generated data, checkpoints, ONNX files, and bundle files out of Git history.
- This repository previously had large data/model artifacts removed from history; avoid reintroducing them.
