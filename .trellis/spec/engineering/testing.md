# Testing

> Conventions for `tests/` (28 files, plain pytest). Exemplars: `tests/test_bi_eg_traj_lg_forward.py`, `tests/test_freq_line_v3.py`, `tests/test_bi_eg_pglg_loss.py`, `tests/test_bi_eg_traj_lg_gradients.py`.

---

## Invocation (form matters)

```bash
python -m pytest tests                # from repo root — the supported form
```

There is no `conftest.py`, no `tests/__init__.py`, no pytest.ini. Cross-file helper reuse (`from tests.test_bi_eg_traj_lg_forward import _tiny_config`) works only because `python -m pytest tests` from repo root puts CWD on sys.path. Bare `pytest` from elsewhere breaks imports.

## File & Function Conventions

- One file per src unit: `test_<unit>.py` mirroring the module (`test_trajectory_correlation.py` ↔ `src/module/blocks/trajectory_correlation.py`).
- Bare snake_case functions, no test classes; helpers defined in-file as module-private `_helper` functions.
- Parametrize sparingly with inline tuples: `@pytest.mark.parametrize("shift_t,shift_f", [(2,1),(-2,1),...])` (`tests/test_trajectory_correlation.py:39`).

## Building Models in Tests: `_tiny_config` Pattern

Do **not** load Hydra yamls in unit tests. Instantiate the Config dataclass directly with tiny dimensions:

```python
# tests/test_bi_eg_traj_lg_forward.py:8-87 (shape)
def _tiny_config(**overrides):
    cfg = BiEGTrajLGNetConfig(frame_num_max=16, freq_num=32, pglg={...})
    ...
    return cfg
```

Dicts/tuples are accepted because the config classes coerce. OmegaConf appears only in config-pinning tests: `tests/test_line_simulation_config.py` loads the real `config/data/simulation/line_sim_v3.yaml` via `Path(__file__).parents[1]` to pin it; `tests/test_new_simulation_curriculum.py` passes a plain dict where code only calls `.get()`.

## Assertions & Numerics

- Shapes: literal tuple equality (`outputs["seg"].shape == (2, 1, 16, 32)`) or prefix slices (`shape[:2] == (2, 4)`).
- Numerical health: `torch.isfinite(loss/grads).all()`; equivalence: `torch.allclose` / `torch.equal`; exact counts: `diagnostics["positive_count"].item() == 4*100`.
- Error contracts: `pytest.raises(ValueError, match="at most one primary loss")` (`tests/test_freq_line_v3.py:83-87`).
- White-box testing is the norm: private/static methods are tested directly (`model._segmentation_loss`, `LineSpecDetecTask._align_valid_mask`, callback `_plan` / `_stratified_subset`).

## CPU vs CUDA & Determinism

- Default: CPU + tiny tensors (`torch.randn(2, 1, 16, 32)`). Gate anything full-size (≥256×256) behind `@pytest.mark.skipif(not torch.cuda.is_available(), reason="full-size test requires CUDA")` — currently exactly one such test (`test_bi_eg_traj_lg_forward.py:153-164`).
- Seed explicitly (`torch.manual_seed(...)`) only when the assertion needs determinism; most forward tests use unseeded randn with loose assertions.
- For CPU backward-determinism tests on Torch 1.11, pin threads inside try/finally and comment why: grouped-conv backward is nondeterministic at high thread counts (`tests/test_bi_eg_traj_lg_gradients.py:15-34`).
- File-based tests write manifests/npy pairs into pytest's built-in `tmp_path` (`tests/test_simulate_line_dataset.py:5-19`).

## When You Add a Feature

Every new model/block/loss/config-group change gets a test following the patterns above — the existing suite is the review baseline (`trellis-check` runs against these conventions).
