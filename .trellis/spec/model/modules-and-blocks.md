# Modules & Blocks

> Conventions for `src/module/` networks and `src/module/blocks/` submodules. Exemplar: `src/module/blocks/ridge_encoder.py`.

---

## Where Things Go

- New PG-LGNet-family / line-detection submodules go under **`src/module/blocks/`** with snake_case filenames and PascalCase class names (`trajectory_correlation.py` → `TrajectoryCorrelation`). Add an export to `src/module/blocks/__init__.py` (current exports at :1-19).
- Full standalone networks (a whole new generation) live directly in `src/module/<Name>.py`, CamelCase file name matching the network family (`FreqLineNetV3.py`, `PGLGNet.py`).
- Do **not** import from `src/model/` inside `src/module/` — layering runs model → module → blocks. The single existing violation is `src/module/PGLGNet.py:11`; don't add more.

## Block House Style

From `src/module/blocks/ridge_encoder.py`:

- Private helpers underscore-prefixed: `_cfg_get(cfg, key, default)` for dict/OmegaConf-tolerant reads (:8+), `_as_tuple` for scalar-or-sequence coercion, `_MeanBranch`-style private nn modules.
- String-based factories instead of hardcoded classes: `build_norm("batch"|"group"|"layer")`, `build_activation("relu"|"gelu"|"silu")` (:30-56), mirrored in `src/module/FreqLineNetV3.py:26-39`.
- Blocks accept plain dicts as config sections; they never import OmegaConf or Hydra.

## Numerical Conventions (stability-first)

These are deliberate design choices repeated across generations — keep them:

- **Conservative gating init**: zero-init gate convs, bias `-2.0` or `logit(0.9)=2.1972246`, layerscale gamma `1e-3` (`src/module/FreqLineNetV3.py:99-101,228-248,332-337`); bounded residual scales like `residual_scale_init=0.05, max 0.30` (`src/model/BiEGTrajLGNet.py:55-56,75-76`).
- fp32 upcasting for numerically sensitive ops (OTA equalization disables autocast, `FreqLineNetV3.py:245-264`; diagnostics force fp32 accumulation because FP16 counters overflow).
- Disabled branches produce graph-connected zeros rather than skipping terms: pattern `logits.sum()*0.0` (see `.trellis/spec/training/task-loss-metrics.md`).

## Anti-Patterns

- Don't copy speaker-era modules from `src/module/` root (~40 legacy files); check `.trellis/spec/architecture/legacy-zones.md` first.
- Don't apply sigmoid/softmax in decoders or heads that feed losses.
- Don't hardcode norm/activation choices when a `build_norm`-style factory already exists in the file family you're extending.

## A2-S bounded correspondence

`experiment_variant=A2S` preserves A2 topology and fixes correlation hidden width to28. Signed lags ±{1,2,4,8}, offsets -3..3, learned null and strict candidate validity define one joint distribution. Q/K/V use pre-Drift L3. Lag weights are not renormalized at boundaries; C=N/max(m,eps), exact-zero C at zero mass; final residual is x+alpha*m*(mixed-fused), x=Drift(L3). No old confidence head is constructed on this path. Accumulate/divide and log probability CE in FP32 under autocast to avoid zero-probability FP16 underflow.

## Opt-in shared candidate score

`trajectory_correlation.candidate_score` defaults to `category` for exact legacy
behavior. `shared_correlation` is an opt-in A2-only readout: each valid lag/offset
logit is its existing normalized Q/K correlation multiplied by a single shared
positive `exp(shared_score_log_scale)`, initialized to one. It has no offset
class bias or position-specific head; the existing structure encoder still
drives confidence. The mixer retains the existing candidate mask and lag policy.
It does not change data, value, fusion or losses. It is an experimental scoring
choice, not a claim that raw correlation already identifies same-line evidence.
