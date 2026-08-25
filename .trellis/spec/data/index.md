# Data Layer Guidelines

> `src/data/`: datasets, online simulation, preprocessing, batches. Exemplars: `simulate_line_dataset.py`, `line_scene.py`, `spec_augment.py` (_v2 generators), `training_batch.py`.

---

## Guidelines Index

| Guide | Description |
|-------|-------------|
| [Dataset & Simulation Contract](./dataset-and-simulation.md) | WavDataModule dispatch, SimulateConfig, semantic seeding, mask semantics, spectrogram contract, H0 handling |

---

## Trusted Exemplars

- `src/data/module/simulate_line_dataset.py` — all active line datasets + `WavDataModule`.
- `src/data/preprocess/line_scene.py` / `line_targets.py` — scene generation and target/valid-mask construction.
- `src/data/preprocess/spec_augment.py` — `_v2` simulators + Kaldi spectrogram extraction (`extract_spectrogram`, :80-102).
- `src/data/training_batch.py` — sample/batch dataclasses.
- Configs: `config/data/dataset/line_dataset.yaml`, `config/data/simulation/line_sim_v3.yaml`.
- Tests: `tests/test_simulate_line_dataset.py`, `tests/test_line_scene_seed_streams.py`, `tests/test_online_dataset_roles.py`.

## Quick Rules

- New dataset classes belong in the active files above (or a new file in `src/data/module/` following the shim pattern only if it is a genuine 1-class alias).
- Never edit `src/data/preprocess_copy/` (broken legacy copy) or v1 simulator bodies in `spec_augment.py` (shadowed by `_v2` rebinds) — see `.trellis/spec/architecture/legacy-zones.md`.
- OTA background equalization does **not** live in the data layer; it happens inside model input adapters.
