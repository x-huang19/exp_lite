# Training Layer Guidelines

> `src/task/`, `src/loss/`, `src/callbacks/`, `src/metrics/`, `src/pipeline/`, plus the training loop in `src/train.py`.

---

## Guidelines Index

| Guide | Description |
|-------|-------------|
| [Task, Loss & Metrics](./task-loss-metrics.md) | LineSpecDetecTask wiring, multi-task loss composition, logits-in rule, metric aggregation and thresholds |
| [Callbacks, Checkpoints & DDP](./callbacks-checkpoints.md) | Curriculum callbacks, role checkpoints, best-manifest JSON, DDP find_unused_parameters coupling |

---

## Trusted Exemplars

- Task: `src/task/LineSpecDetec.py` (active), `src/task/base.py`.
- Losses: `src/loss/freq_line_false_alarm_loss.py` (canonical logits-in/dict-out style), `bi_eg_pglg_loss.py`, `pglg_loss.py`, `line_target_utils.py`.
- Callbacks: `src/callbacks/freq_line_curriculum.py`, `new_simulation_curriculum.py`, `freq_line_checkpoint.py`.
- Metrics: `src/metrics/freq_line_diagnostics.py`.
- Pipeline: `src/pipeline/hard_sample_controller.py` (pure-cfg mutation, no trainer coupling).
- Tests: `test_freq_line_v3_loss_composition.py`, `test_bi_eg_pglg_loss.py`, `test_freq_line_curriculum.py`, `test_new_simulation_curriculum.py`, `test_freq_line_diagnostics.py`.

## Quick Rules

- Losses consume **raw logits**; sigmoid lives inside the loss functions or at val/inference boundaries only.
- Disabled loss terms still return graph-connected zeros (`logits.sum()*0.0`), never skipped tensors.
- Curriculum state mutates at epoch boundaries **without** rebuilding trainer/optimizer — legacy Trainer-rebuilding loops in `src/train.py` are fenced off (see `.trellis/spec/architecture/legacy-zones.md`).
