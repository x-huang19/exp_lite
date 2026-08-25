# Model Wrapper Contract

> What every active training wrapper in `src/model/` must provide. Exemplars: `src/model/BiEGTrajLGNet.py`, `BiEGPGLGNetLite.py`, `FreqLineNetV3.py`.

---

## 1. File & Class Naming

- CamelCase file == model family name: `BiEGTrajLGNet.py` contains `BiEGTrajLGNetConfig` + wrapper class. The `*Config` suffix is **mandatory**: `src/build.py:63-64` derives the runtime class by stripping `Config` from `_target_` (`name[:-6]`), so `_target_: src.model.BiEGTrajLGNet.BiEGTrajLGNetConfig` requires a sibling class named `BiEGTrajLGNet` in the same module.
- Wrapper class suffix is inconsistent historically (`FreqLineNetV3Model` has it; BiEG wrappers don't) — either is acceptable; the Config suffix is not negotiable.
- yaml basename matches the config group used in defaults (`model: bi_eg_traj_lg` ↔ `config/model/bi_eg_traj_lg.yaml`).

## 2. Config Dataclass Pattern

```python
# src/model/BiEGPGLGNetLite.py:32-42 (shape of the pattern)
@dataclass
class BiEGPGLGNetLiteConfig:
    frame_num_max: int = 256
    freq_num: int = 256
    ...
    pglg: Any = field(default_factory=dict)   # nested sections stay dicts
```

- Flat scalar fields for simple knobs; nested sections as plain dicts read defensively via a local `_cfg_get(cfg, name, default)` helper (works for both dict and OmegaConf nodes) — see `src/module/PGLGNet.py:18-23`, `src/model/BiEGTrajLGNet.py:98-108`.
- Defaults are mirrored in module-level `_default_cfg()` factories (`BiEGTrajLGNet.py:22-95`). Keep dataclass defaults and `_default_cfg()` in sync.
- Loss sub-configuration lives inside the model yaml (`loss:` tree in `config/model/FreqLineNetV3.yaml:67-103`), constructed inside the wrapper: `self.loss = BiEGPGLGLoss(_cfg_get(cfg, "loss", {}))` (`BiEGPGLGNetLite.py:85`).

## 3. `.build()` Classmethod

Called as `ModelClass.build(model_cfg, cfg.checkpoint, offset=cfg.spk_offset)` (`src/build.py:66-70`). Contract:

- Accept `(cfg, checkpoint=None, **kwargs)` — swallow legacy `offset` via kwargs (`BiEGTrajLGNet.py:386-387`).
- Checkpoint loading is **lenient and loud**: strip `model.` / `module.` prefixes, `load_state_dict(strict=False)`, log what loaded; raise if nothing loaded when a checkpoint was requested (`src/model/FreqLineNetV3.py:610-644`, `BiEGTrajLGNet.py:389-393`).

## 4. Forward Method Family

| Method | Returns | Consumed by |
|---|---|---|
| `forward(x)` | dict of logits, mandatory key `"seg"` | inference scripts, tests |
| `forward_train(audio, label, ...)` | `(aux_loss_scalar, total_loss)` | `LineSpecDetecTask.training_step_core` (`src/task/LineSpecDetec.py:786-791`) |
| `forward_val(audio, label, ...)` | `(aux, total, pred_prob, target, logits)` | validation path (:914-917; older paths return 4-tuple — task unpacks both) |
| `forward_pair(audio, label, neg, neg_label, ...)` | pair-consistency outputs | consistency training (:773-780) |
| `forward_inference(_x)` | inference-ready outputs | eval scripts |

Rules:

- **No sigmoid inside segmentation heads.** Heads emit raw conv logits (`src/module/blocks/line_heads.py:62-84`; `PGLGHeads.forward` hard-requires the seg head :43-45). Apply sigmoid only to produce human-facing predictions at wrapper boundaries (`BiEGPGLGNetLite.py:158`) or inside losses (`src/loss/bi_eg_pglg_loss.py:27`). Losses and metrics consume raw logits.
- Normalize input to `[B, C, T, F]` at the model edge with an `_as_4d`-style helper that accepts `[B,T,F]`, unsqueezes channel, coerces float, raises otherwise (`BiEGTrajLGNet.py:232-238`, `FreqLineNetV3.py:237-243`).
- OTA equalization happens in the model input adapter (`PhysicsInputAdapter` with `input_mode ∈ {raw, equalized, raw_plus_equalized}`, `src/module/PGLGNet.py:140-177`), never in the dataset.
- After each forward, stash detached stats: `self.last_loss_logs` (must include `loss_total`) and `self.last_batch_diagnostics`. The task logs them per step via `getattr(self.model, "last_loss_logs", {})` (`LineSpecDetec.py:250-252,766-771,1208-1225`). Namespaced slash-keys are fine (`"traj/"`, `"memory/"` — `BiEGTrajLGNet.py:344-350`).
- If your model reuses BiEG task/build wiring, set class attribute `is_bi_eg_pglg_lite = True` (documented at `src/model/BiEGTrajLGNet.py:112`). FreqLineNetV3-family sets `is_freq_line_v3 = True`.
- Optional branches must be gated by config `enable` flags into `None` or `nn.Identity()` — no dead weights, no dead params (`BiEGPGLGNetLite.py:61-72`, heads toggles in `line_heads.py:36-60`).

## 5. Wiring Hooks You Must Not Break

- Task detection uses duck-typed flags read at `src/task/LineSpecDetec.py:66-68` — a new model without its flag falls into the wrong branch.
- `build_trainer` matches model targets by substring for callback selection (`is_bi_eg_model` over `"BiEGPGLGNetLite"/"BiEGTrajLGNet"`, `src/build.py:128-146`; `model_name == "FreqLineNetV3"` checks :170-192). If you add a new family, decide explicitly which checkpoint set applies.
