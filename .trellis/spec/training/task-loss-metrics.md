# Task, Loss & Metrics

> How `LineSpecDetecTask` drives models, how losses compose, and how epoch metrics aggregate. Evidence: `src/task/LineSpecDetec.py`, `src/loss/*`, `src/metrics/freq_line_diagnostics.py`.

---

## 1. Task Wiring

- `build_task` dispatches on the string `cfg.task`; active value for line detection is `"LineSpecDetec"` (`src/build.py:118-119`). Valid values: classification | Rebuild | LineSpecDetec | ssl_line_detection; anything else raises ValueError.
- The task calls only the model's public contract: `forward_train(audio_input, label, is_noise_only=..., valid_mask=...)` → `(aux_loss, total)` (:786-791); `forward_val(...)` unpacks a 4- or 5-tuple ending in logits (:914-917). Model-family routing is by duck-typed flags read once in `__init__`: `is_deeplofar`, `is_freq_line_v3`, `is_bi_eg_pglg_lite` (:66-68).
- Per-step training logs come from the model's detached `last_loss_logs` / `last_batch_diagnostics` dicts via `getattr(self.model, "last_loss_logs", {})` — never from re-computing losses in the task (:250-252, :766-771, :1208-1225).
- Rank-sync discipline: no collectives inside training_step (comment at :754-760); metrics sync with `sync_dist=True` at epoch-end aggregation only.

## 2. Loss Composition

Three active styles:

| Style | Where | Shape |
|---|---|---|
| Inline multi-term (FreqLineNetV3) | `FreqLineNetV3Model._segmentation_loss` (`src/model/FreqLineNetV3.py:332-482`) | total = primary + weighted local-structure + ring + hard-negative + gate-reg + H0 terms; ~30 detached keys stashed on `self.last_loss_logs` |
| Two-term masked objective (BiEG family) | `BiEGPGLGLoss.forward(outputs, mask_obs, valid_mask=None) -> (total, logs)` (`src/loss/bi_eg_pglg_loss.py:47-87`) | masked asymmetric focal on `outputs["seg"]` (weight 1.0) + masked BCE on `outputs["local"]` (weight 0.2); masks cropped to reference shape |
| Dict-driven multi-task (PGLGNet) | `PGLGLoss` (`src/loss/pglg_loss.py:61-148`) | per-task sub-dicts `{enable, weight}`; seg bce_dice default, optional centerline/distance/false_positive/ridge_aux/deep_supervision |

Conventions that hold across all three:

- **Logits in**: every loss applies its own sigmoid/softplus (`binary_cross_entropy_with_logits`, `dice_loss_with_logits`, `masked_asymmetric_focal`). Never pass probabilities into a loss that expects logits.
- **Graph-connected zeros**: disabled/optional terms return `logits.sum()*0.0` so DDP gradient discovery stays happy (`freq_line_false_alarm_loss.py:129,180,217`; `FreqLineNetV3.py:387,395-425`).
- **Detached logging**: every logged stat is `.detach()`ed (docstring promise at `freq_line_false_alarm_loss.py:1-6`).
- Primary-loss selection errors loudly: `pytest.raises(ValueError, match="at most one primary loss")` pinned by `tests/test_freq_line_v3.py:83-87`.
- H0 rows are identified by explicit batch flags first, falling back to empty-target detection with `h0_source` logged (`FreqLineNetV3.py:399-409`).

## 3. Metrics & Thresholds

- Single shared module: `src/metrics/freq_line_diagnostics.py`. `compute_segmentation_diagnostics(logits, target, ...)` returns **sums/counts** (not batch means) for globally-weighted epoch reduction; handles `[B,T,F]` and `[B,1,T,F]`; forces fp32 accumulation (FP16 counters overflow, :59-60).
- Tolerance metrics: exact TP plus ±1-bin / ±2-bin frequency-tolerance hits with asymmetric dilations (:80-95); FP geometry is opt-in (`include_false_alarm_geometry=True`) because it is too slow per step.
- Thresholds live in two places — don't conflate them:
  - decision threshold `threshold: 0.5` — top-level train config key (`config/train_freq_line_v3.yaml:29`);
  - label binarization `target_threshold: 0.2` — model config (`config/model/FreqLineNetV3.yaml:64`).
- Epoch aggregation in the task accumulates running sums/maxes (`_update_freq_stats`, :250-311), DDP-reduces with SUM except max-keys (:378-383), then derives `line_precision/recall/f1`, tolerance ratios, H0 stats.
- Public monitor names consumed by checkpoints: `val_line_f1`, `val_robust_f1`, `val_combined_score = 0.6*anchor_f1 + 0.4*robust_f1` (:985-1082). Renaming these breaks checkpoint monitors.

## Anti-Patterns

- Don't compute metrics per-batch-mean then average means — the codebase deliberately sums counts for global weighting.
- Don't add a new loss term without: enable flag, weight key, graph-connected zero when disabled, detached log keys, and a test (see exemplar tests above).

## v4 correspondence metadata

Task passes `batch.metadata` as `line_metadata` when the wrapper has `corr_supervision_enabled` or opt-in `line_balanced_supervision_enabled`. Network forward accepts only input. Wrapper samples one crop and shares it with segmentation, valid masks and per-line metadata. Only one L_corr is added; soft offsets come from actual emitted frequency differences, null from known absence/out-of-domain. Unknown, transition, coarse collision and conflicting identities are ignored only for correspondence. An inactive query sharing a coarse cell with another active component must not become background null. The optional paired evaluator in the shared segmentation adapter does per-frame one-to-one run/component matching and reports unmatched alongside frequency error.

## Opt-in line-balanced local supervision

Independent `model.loss.position` defaults off and adds only `weight * Lpos`
(fixed treatment weight0.005, radius1Hz) to the original total. It retains the
original pixel local BCE and is mutually exclusive with line_balanced. Task also
passes metadata for `position_supervision_enabled`. Training and offline weak
coverage share `local_frequency_masks`, including overlap, boundary, unknown,
off, valid, full-window and representable-grid conditions. Centroid normalization
is per independent support, then per eligible line. No inference feature changes.

`BiEGPGLGLoss.local.line_balanced` defaults off; legacy numerical behavior/logs remain unchanged.
On native full-resolution local/seg grids only: replace local positive BCE with per-line normalized
positive contributions, retaining the original total positive mass and background negatives.
Ambiguous positives retain pixel BCE. Independent +/-1Hz positional windows use seg sigmoid-mass
centroids; skip overlapping/invalid/off/unknown/boundary windows. Position coefficient0.1 inside
the existing local weight0.05; no full-frequency softmax or other-line negatives. Coverage counts
are detached logs. See task LOCAL_LINE_SUPERVISION.md and tests/test_line_balanced_local_loss.py.
