# Architecture Guidelines

> How this repository is wired: layers, generations, contracts, and fenced-off legacy zones.

---

## Guidelines Index

| Guide | Description |
|-------|-------------|
| [Overview](./overview.md) | Layer map, active model generations, build/train flow, core contracts |
| [Legacy Zones](./legacy-zones.md) | Dead/stale areas to fence off; do not use them as patterns |

---

## Quick Facts

- Single-repo PyTorch Lightning 1.6.5 + Hydra project for **spectrogram-based narrowband line detection** (Kaldi-style magnitude spectrograms, 1 Hz/bin, 1 s/frame).
- Active generations: `FreqLineNetV3`, `PGLGNet` / `BiEGPGLGNetLite` / `BiEGTrajLGNet`; legacy `FLDNet` for standalone wav inference.
- Entrypoint: `train.py --config-name <train config>` → `src/train.py::train` → `src/build.py::build_*`.
- Validation runs inside container `hx4` at `/workplace/exp_lite`; host shell lacks Python ≥ 3.9 (`environment.yml`: py3.9.7, torch 1.11.0+cu113).
- Existing convention docs: `AGENTS.md`, `CLAUDE.md`. There is no README/docs dir.

---

**Language**: documentation is written in English (matching `AGENTS.md` / `CLAUDE.md`).
