# Dataset & Simulation Contract

> How line-detection data is produced and what the model may assume. Evidence: `src/data/module/simulate_line_dataset.py`, `src/data/preprocess/line_scene.py`, `line_targets.py`, `spec_augment.py`.

---

## 1. Spectrogram Contract

- Kaldi-style **magnitude** spectrograms via `torchaudio.compliance.kaldi.spectrogram` with `round_to_power_of_two=False, preemphasis=0, remove_dc_offset=False, dither=0, raw_energy, hanning`, then exp→sqrt back to magnitude; cropped to `n_freq` (`extract_spectrogram`, `src/data/preprocess/spec_augment.py:80-102`).
- Standard grid: **1 Hz/bin, 1 s/frame (no overlap)**; default scene size `[256 frames, 256 freqs]`; fs 2000.
- OTA background equalization is a *model-side* concern (`PhysicsInputAdapter` / `_equalize`), never a dataset transform.

## 2. Dataset Classes & Dispatch

All active datasets live in `src/data/module/simulate_line_dataset.py`; explicit-name files are thin shims:

| Class | Role | Lines |
|---|---|---|
| `Dataset` | offline pre-augmented npy manifests (aliased as `OfflinePreaugmentedDataset`) | :100-138 |
| `DatasetOnlineGenerate` | fully online simulation | :204-402 |
| `DatasetOnlineGenerateRandomLength` | variable-length; generation happens in collate | :404-435 |
| `TestDataset` | validation; key embeds source SNR name | :437-503 |
| `FixedSceneOnlineRenderDataset` | shim subclass force-setting `data_mode="fixed_scene_online_render"` | `fixed_scene_online_dataset.py:6-11` |

`WavDataModule.setup()` dispatches by flags (`Online&&Generate&&!RandomLenth` → generate/fixed-scene by `data_mode`; else legacy `DatasetOnline`; else offline) — `simulate_line_dataset.py:731-798`. Offline mode with `offline_h0_enabled` raises `FileNotFoundError` listing missing manifests (:750-764).

Hydra wiring follows the repo-wide Config-surgery rule: dataset configs target `...WavDataModuleConfig`; `build_dataset` strips `Config` to find `WavDataModule` (`src/build.py:44-60`). Datasets receive `(dataset_cfg, dataloader_cfg, train_pipeline)` then `.setup()`, `.summary()`.

## 3. Simulation Parameters

- Defaults in `SimulateConfig` (`simulate_line_dataset.py:505-574`): seed 7777, SNR range `[-18,-26]` (negative dB — order irrelevant to `rng.integers(lo, hi+1)`), intermittency/jitter/grouping defaults, robust-val block (`robust_val_samples 600`, seed 1729), track-type probabilities, structured H0 ratio.
- The yaml mirror of record is `config/data/simulation/line_sim_v3.yaml` (scene: track types, variation ranges 2–5 Hz, `prevent_crossing`, clustering; render: Markov visibility matrix, jitter, noise `h0_ratio .10`). It is pinned by test `tests/test_line_simulation_config.py` — changing it requires updating that test.
- Scene/render separation: `LineScene`/`SimLine` dataclasses + bounded-excursion `generate_stateful_track` + non-crossing placement + Markov visibility in `src/data/preprocess/line_scene.py:19-281`.
- Targets: `track_to_mask` / `build_line_targets` produce `mask_obs` + `mask_latent`; `build_observability_valid_mask` zeroes latent-but-unobserved pixels so they are not trained as negatives (`src/data/preprocess/line_targets.py`).

## 4. Mask Semantics (batch contract)

From `src/data/training_batch.py` (`SpecLineDataSample`/`SpecLineDataBatch`, :14-134):

- `ground_truth` = observed mask (`mask_obs`); `mask_latent` = latent truth; `valid_mask` = 0 where unobservable or time-masked. Losses and metrics multiply by `valid_mask`.
- `is_noise_only` marks H0 rows; collate materializes defaults (ones valid_mask, label clone of mask_latent, bool tensor).
- Time masking multiplies `valid_mask` and zeroes labels in masked rows post-render (`simulate_line_dataset.py:376-386`).

## 5. Seeding: Semantic Streams, Never Worker Identity

- Per-sample determinism uses stream-coded seeds independent of DataLoader worker id: `make_seed(base, idx, epoch, stream)` with scene=101 / render=211 / noise=307 / time_mask=401 / robust=503 (`src/data/preprocess/line_scene.py:84-94`); `make_sample_seed` deliberately drops worker_id (`simulate_line_dataset.py:33-37`). Invariant tested by `tests/test_line_scene_seed_streams.py`.
- Global seeding: `seed_everything(cfg.seed, workers=True)` once in `src/train.py:289`.
- Fixed-scene mode pins scene_epoch=0; render seeds offset by |snr| (`line_scene.py:102-111`).
- Scene failures retry up to `max_scene_attempts` from the same semantic stream (:309-344).

## 6. H0 (Noise-Only) Handling

- Online H0 selection is deterministic per index (`_is_h0_index`, Bresenham-style) giving exactly `round(len*ratio)` samples every epoch regardless of worker order (:40-55).
- Structured H0 renders: white background matched to H1 power prior + tonal/drift/transient artifacts (`generate_structured_noise_only_spec`, `spec_augment.py:1160-1204`).
- Offline H0 manifests: lines `{spec.npy} {label.npy} 1` (third column = explicit h0 flag), written by `scripts/generate_offline_h0.py` as `h0_gt_-{snr}.txt`.

## 7. Validation Loaders

`WavDataModule.val_dataloader` returns `[anchor, robust?, h0?]` in that order; downstream code keys off `dataloader_idx` (`simulate_line_dataset.py:860-888`; consumed at `src/task/LineSpecDetec.py:608-700`). Preserve ordering when touching val loaders.

## Anti-Patterns

- Don't add per-worker RNG dependence; any new randomness must route through semantic streams.
- Don't move spectrogram extraction or OTA smoothing into datasets/models inconsistently with §1.
- Don't edit `preprocess_copy/` or v1 simulators (see `.trellis/spec/architecture/legacy-zones.md`).

## v4-mainline (opt-in)

`simulation.version=line_sim_v4_mainline` selects the independent physical protocol; v3 defaults stay unchanged. `DatasetOnlineGenerate.v4_sample_descriptor` is the authoritative split/scene/SNR recipe used by rendering and manifests. Train has the frozen 30/20/20/10/20 mixture, val/test contain A/B/C/D/H0 quartets plus noise with independent seeds. Validation SNR is fixed mixed [-28,-19] across epochs.

Weak nonzero amplitudes keep positive labels; true-off is negative; unknown and fixed transition boundaries are ignored with known-positive priority. `line_tracks` contains actual emitted frequencies, physical states and exact sample-envelope recipes; metadata is loss/evaluation-only. Add neighbors after fixing base clean power and background. Base-scene failures use bounded deterministic retries of scene RNG only, preserving all pair members' background and state streams.
