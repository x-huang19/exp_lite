# Model Layer Guidelines

> `src/model/` (Lightning wrappers), `src/module/` (pure networks), `src/module/blocks/` (submodules).

---

## Guidelines Index

| Guide | Description |
|-------|-------------|
| [Wrapper Contract](./wrapper-contract.md) | Config dataclass + `.build()` + forward_train/val/pair/inference contracts, logits rule, diagnostics side-channel |
| [Modules & Blocks](./modules-and-blocks.md) | Network code conventions: gating, init, norm/activation factories, where new submodules go |

---

## Trusted Exemplars (new work should copy these)

1. `src/model/BiEGTrajLGNet.py` — most complete modern wrapper contract (typed `_default_cfg()`, all five forward methods, `inference_ablation` gating, lenient `.build()`).
2. `src/model/BiEGPGLGNetLite.py` — the compact template of the same contract (~180 lines).
3. `src/model/FreqLineNetV3.py` — reference for inline multi-loss composition and checkpoint-compat loading.
4. `src/module/blocks/ridge_encoder.py` — house style for blocks (`_cfg_get`, `_as_tuple`, `build_norm`/`build_activation`).
5. Matching tests: `tests/test_bi_eg_traj_lg_forward.py`, `tests/test_bi_eg_pglg_loss.py` (see `.trellis/spec/engineering/testing.md`).

## Hard Rules (details in child docs)

- Segmentation heads output **raw logits** — no sigmoid inside heads; sigmoid only at val/inference boundaries or inside losses.
- Model input is normalized to `[B, C, T, F]` at the model edge by a `_as_4d`-style helper.
- New PG-LGNet-family submodules go under `src/module/blocks/` (snake_case) and are re-exported in `blocks/__init__.py`.
