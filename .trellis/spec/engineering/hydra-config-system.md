# Hydra Config System

> How `config/` is organized and what the runtime actually reads. Evidence: `train.py`, `src/build.py`, `src/train.py`, active yamls.

---

## 1. Entrypoint & Resolvers

- `train.py` (22 lines) registers OmegaConf resolvers from `src/utils.py:203-210` — `path` → `Path(x)`, `sum`, `axb` — then `@hydra.main(config_path='config', config_name='train', version_base='1.1')` delegates to `src/train.py::train`.
- `${path:` / `${sum(` / `${axb(` are used by **zero** tracked yamls; they exist because `line_inference_wav.py` / `line_inference_dirs.py` re-register them at module level. Don't rely on them in new configs without registering.
- Portable-path idiom: `${oc.env:PWD}` for repo-relative data (val manifests, pipeline CSVs, inference paths); `${now:%Y-%m-%d_%H-%M-%S}` feeds `tag:`.

## 2. The `_target_` Config-Surgery Rule (most important)

Every dataset/model yaml's first meaningful key targets a **Config dataclass**:

```yaml
_target_: src.model.BiEGTrajLGNet.BiEGTrajLGNetConfig
```

`build_model` / `build_dataset` split at the last dot and strip the trailing `Config` (`name[:-6]`) to find the sibling runtime class in the same module (`src/build.py:47-49,63-64`). Consequences:

- A Config class not ending in exactly `Config`, or missing the sibling class, fails at import time with no friendly message.
- Models additionally need `ModelClass.build(model_cfg, checkpoint, offset)`; datasets get `(dataset_cfg, dataloader_cfg, train_pipeline)` then `.setup()`.
- Optimizer groups keep `_convert_: partial` so params/LR can be injected at instantiate time (`config/optim/algo/adamw.yaml:1-2`); tunables are flat-overridden via top-level `optim.algo.{lr, weight_decay}`.

## 3. Group Layout & Train Configs

Standard defaults set: `data/dataloader`, `data/dataset`, optional `data/simulation` + `data/pipeline`, `model`, `optim/algo`, `optim/schedule`, `callback`, `trainer`.

**Defaults-list style**: follow the newer convention with `- _self_` **last** (`train_freq_line_v3.yaml:10`, `train_bi_eg_traj_lg.yaml:11`). Old configs put it first; don't mix styles within one file family.

Required top-level scalar contract on train configs: `seed, gpus, find_unused_parameters, strategy, project_name, experiment_name, mod, stage, task, checkpoint, load_optim, resume, spk_offset, trials, threshold, sample_rate, tag, label_exist, mix_train, train_type, pseudo, save_flag` (+ `save_best_manifest`/`best_manifest_path`; + `new_data_root` to trigger the BiEG new-data curriculum).

Always define `hydra.run.dir`: legacy layout `${oc.env:PWD}/log/${project_name}/${experiment_name}/${mod}/${stage}` or runs layout `${oc.env:PWD}/runs/freq_line_v3/${tag}`. Omitting it strands outputs in date-stamped `outputs/` (both bi_eg configs currently lack it and depend on shell wrappers).

## 4. `task:` and `train_type:` Are Python Dispatch

- `task:` must be one of `classification | Rebuild | LineSpecDetec | ssl_line_detection` (`src/build.py:109-124`) else ValueError.
- `train_type:` selects an if/elif branch in `src/train.py:311-766`. An unknown value **silently does nothing** (see stale `train_pglg_lite_online.yaml`). Active schedules:
  - FreqLineNetV3 curriculum: `online_ger` or `offline` + FreqLineNetV3 model target → `_freq_line_v3_curriculum()`; the literal `train_type=freq_line_v3` branch is plain single-fit, no curriculum.
  - BiEG new-sim curriculum: `new_data_root` set on a BiEG model (callback appended regardless of branch).
  - Legacy branches (`mix`, `online`, `consistency_ger`, `jtc_fine_tune`, `mix_real`, `online_mixnoise`) rebuild Trainer per stage — fenced off, see `.trellis/spec/architecture/legacy-zones.md`.
- Caution: schedule branches mutate `cfg.data.dataset.*` in Python (SNR loops `[20,22,24,26,28]`, val dirs `/workplace/...`), so some YAML fields are not authoritative.

## 5. Paths — Three Known Roots

| Root | Where |
|---|---|
| `/workplace/exp_lite/...` | container hx4 form — preferred for host-absolute paths; used by `train.yaml` ×5, `train_pglg_online.yaml:63`, `train_freq_line_v3.yaml:66-67` |
| `/home/data/exp_lite/...` | older dataset yamls (`line_dataset.yaml:10-13`, mix/jtc/ssl variants) |
| `/data/gpfs/panguanglin/...` | `new_data_root` in both bi_eg configs (:43) |

Prefer `${oc.env:PWD}` where data ships with the repo; otherwise use the hx4 form with a comment explaining why an absolute path is unavoidable.

## Anti-Patterns (verified)

- Don't treat `config/ablation/pglgnet_ablation.yaml` presets as auto-applied — nothing reads `cfg.ablation`; they are copy-paste override menus invoked with `+ablation=...` plus manual dot-key overrides.
- Don't copy whole-file train configs for a one-line difference without noting the clone (current state: `train_bi_eg_traj_lg.yaml` ≡ `train_bi_eg_pglg_lite_new.yaml` except `model:`).
- Don't add entries to dead knobs: unused resolvers, top-level `logdir:` (never read), speaker-era `callback/default.yaml` monitor `val_LLA`.
- Broken nominal default: bare `python train.py` cannot compose (`train.yaml` references nonexistent groups) — always pass `--config-name`.
