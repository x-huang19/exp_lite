"""Unified count-based segmentation evaluator (trajlg-evaluation-harness E1/E2).

One evaluator for FreqLineNetV3, BiEG baselines, and every TrajLG rung so
numbers are compared on identical post-processing, thresholds, and estimands:

- Global micro counting: integer/float COUNTS are accumulated first and
  ratios are derived exactly once, globally (never averages of per-batch
  ratios).
- A single primary threshold (default 0.5) and a single shared
  post-processing implementation; sweeps are diagnostics, never primary.
- ``valid_mask`` is respected identically for exact/tolerant matching,
  widths, and H0 identity.
- Sample-level H0 statistics: any-detection FAR, false 8-connected-component
  counts, max/top-k probability summaries.
- Deterministic SNR / scene-key buckets plus an "overall" bucket.
- Fully occluded (invalid) pixels are excluded everywhere; masked positives
  are reported separately so nobody mistakes them for recoveries.

Everything emitted by :meth:`state` is mergeable: numeric leaves sum, width
histograms add element-wise. Distributed ranks can therefore each call
``update`` locally and combine with :meth:`merge` before a single global
:meth:`compute`.
"""

import copy
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch import Tensor

from src.metrics.freq_line_diagnostics import compute_segmentation_diagnostics

METRIC_VERSION = "unified-eval-v1"

_WIDTH_BIN_EDGES = tuple(list(range(1, 33)) + [float("inf")])  # widths 1..32, >32

# Diagnostics that are maxima or quantiles are NOT additive across batches or
# ranks; they are excluded from the mergeable state on purpose.
_NON_ADDITIVE_SUFFIXES = ("_p95", "_max")


def _new_counts() -> Dict[str, Any]:
    return {
        "pixel": {},
        "h0_sample_count": 0.0,
        "h0_any_detection_count": 0.0,
        "h0_component_sum": 0.0,
        "h0_component_count": 0.0,
        "h0_prob_max_sum": 0.0,
        "h0_topk_prob_sum": 0.0,
        "sample_count": 0.0,
    }


def _add_counts(target: Dict[str, Any], source: Dict[str, Any]) -> Dict[str, Any]:
    for key, value in source.items():
        if isinstance(value, dict):
            bucket = target.setdefault(key, {})
            _add_counts(bucket, value)
        elif isinstance(value, torch.Tensor):
            target[key] = target.get(key, torch.zeros_like(value)) + value.detach().cpu()
        elif isinstance(value, list):
            # JSON-restored histograms merge element-wise so ranks can
            # reduce serialized states identically to live tensors.
            existing = target.get(key)
            target[key] = (
                list(value) if existing is None else [a + b for a, b in zip(existing, value)]
            )
        else:
            target[key] = target.get(key, 0.0) + value
    return target


def _count_components_8(mask: Tensor) -> int:
    """Count 8-connected components of a boolean [T,F] mask (eval-time CPU)."""
    points = set(map(tuple, torch.nonzero(mask, as_tuple=False).tolist()))
    components = 0
    while points:
        stack = [points.pop()]
        components += 1
        while stack:
            t, f = stack.pop()
            for dt in (-1, 0, 1):
                for df in (-1, 0, 1):
                    candidate = (t + dt, f + df)
                    if candidate in points:
                        points.remove(candidate)
                        stack.append(candidate)
    return components


def _width_histogram(widths: Tensor) -> Tensor:
    """Histogram of predicted run-widths with fixed, mergeable bins."""
    hist = torch.zeros(len(_WIDTH_BIN_EDGES), dtype=torch.float64)
    if widths.numel() == 0:
        return hist
    for width_value in widths.tolist():
        for index, edge in enumerate(_WIDTH_BIN_EDGES):
            if width_value <= edge:
                hist[index] += 1.0
                break
    return hist


class UnifiedSegmentationEvaluator:
    """Accumulate mergeable counts; derive ratios once, globally."""

    def __init__(
        self,
        threshold: float = 0.5,
        compute_widths: bool = True,
        topk: int = 8,
    ):
        self.threshold = float(threshold)
        self.compute_widths = bool(compute_widths)
        self.topk = int(topk)
        self.metric_version = METRIC_VERSION
        self.reset()

    def reset(self) -> None:
        # Buckets always include "overall"; extra keys are deterministic
        # metadata strings like "snr=-20" or "track=smooth_random_walk".
        self._buckets: Dict[str, Dict[str, Any]] = {"overall": _new_counts()}

    # ------------------------------------------------------------- updates

    def update(
        self,
        logits: Tensor,
        target: Tensor,
        valid_mask: Optional[Tensor] = None,
        is_noise_only: Optional[Tensor] = None,
        bucket_keys: Optional[Iterable[str]] = None,
    ) -> None:
        """Accumulate one batch.

        Args:
            logits: [B,T,F] or [B,1,T,F] raw logits.
            target: same shape, binary or soft labels (thresholded internally).
            valid_mask: 1 where supervision/evaluation is meaningful.
            is_noise_only: [B] bool marking H0 samples.
            bucket_keys: optional deterministic strings ("snr=-20",
                "track=constant"); "overall" is always updated too.
        """
        diag = compute_segmentation_diagnostics(
            logits=logits,
            target=target,
            threshold=self.threshold,
            include_false_alarm_geometry=self.compute_widths,
            valid_mask=valid_mask,
        )
        counts = _new_counts()
        pixel = counts["pixel"]
        for key, value in diag.items():
            if key.startswith("predicted_line_width"):
                continue  # replaced by the mergeable histogram below
            if key.endswith(_NON_ADDITIVE_SUFFIXES):
                continue  # maxima/quantiles are not mergeable across batches
            pixel[key] = value.detach().float().cpu()

        probability = torch.sigmoid(logits.float())
        if probability.ndim == 3:
            probability = probability.unsqueeze(1)
        prediction_mask = (probability > self.threshold) & self._valid_like(target, valid_mask)

        if self.compute_widths:
            pixel["width_histogram"] = self._collect_width_histogram(prediction_mask)

        h0_flags = self._h0_flags(is_noise_only, target)
        if h0_flags is not None:
            self._accumulate_h0(counts, probability, prediction_mask, h0_flags)

        counts["sample_count"] = float(target.shape[0])
        keys = ["overall"] + sorted(set(bucket_keys or []))
        for key in keys:
            _add_counts(self._buckets.setdefault(key, _new_counts()), counts)

    # ------------------------------------------------------------ internals

    @staticmethod
    def _valid_like(target: Tensor, valid_mask: Optional[Tensor]) -> Tensor:
        target4 = target.unsqueeze(1) if target.ndim == 3 else target
        if valid_mask is None:
            return torch.ones_like(target4, dtype=torch.bool)
        valid4 = valid_mask.unsqueeze(1) if valid_mask.ndim == 3 else valid_mask
        return valid4.bool().expand_as(target4)

    @staticmethod
    def _h0_flags(is_noise_only: Optional[Tensor], target: Tensor) -> Optional[Tensor]:
        if is_noise_only is None:
            return None
        flags = torch.as_tensor(is_noise_only).reshape(-1).bool()
        if flags.numel() != target.shape[0]:
            raise ValueError("is_noise_only must be a [B] boolean tensor")
        return flags

    def _collect_width_histogram(self, prediction_mask: Tensor) -> Tensor:
        hist = torch.zeros(len(_WIDTH_BIN_EDGES), dtype=torch.float64)
        if prediction_mask.numel() == 0:
            return hist
        # Row padding below mixes the mask with CPU sentinels; move once so
        # CUDA batches never trip a device mismatch in this diagnostic path.
        prediction_mask = prediction_mask.detach().cpu()
        for sample_index in range(prediction_mask.shape[0]):
            for frame_index in range(prediction_mask.shape[-2]):
                predicted = prediction_mask[sample_index, 0, frame_index]
                padded = _pad_row(predicted)
                transitions = torch.diff(padded.to(torch.int8), dim=0)
                starts = torch.nonzero(transitions == 1, as_tuple=False).flatten()
                ends = torch.nonzero(transitions == -1, as_tuple=False).flatten()
                if starts.numel() and ends.numel():
                    widths = (ends[: starts.numel()] - starts[: ends.numel()]).float()
                    hist += _width_histogram(widths)
        return hist

    def _accumulate_h0(
        self,
        counts: Dict[str, Any],
        probability: Tensor,
        prediction_mask: Tensor,
        h0_flags: Tensor,
    ) -> None:
        indices = torch.nonzero(h0_flags, as_tuple=False).flatten().tolist()
        counts["h0_sample_count"] += float(len(indices))
        for index in indices:
            sample_pred = prediction_mask[index, 0]
            sample_prob = probability[index, 0]
            if bool(sample_pred.any()):
                component_count = _count_components_8(sample_pred.cpu())
                counts["h0_any_detection_count"] += 1.0
                counts["h0_component_sum"] += float(component_count)
                counts["h0_component_count"] += 1.0
            flat_prob = sample_prob.flatten()
            k = min(self.topk, flat_prob.numel())
            counts["h0_prob_max_sum"] += float(flat_prob.max())
            counts["h0_topk_prob_sum"] += float(flat_prob.topk(k).values.mean())

    # ------------------------------------------------------- merge / state

    def state(self) -> Dict[str, Any]:
        return copy.deepcopy(self._buckets)

    def load_state(self, state: Dict[str, Any]) -> None:
        self._buckets = copy.deepcopy(state)

    @staticmethod
    def merge(states: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        merged: Dict[str, Any] = {}
        for state in states:
            _add_counts(merged, state)
        return merged

    # ------------------------------------------------------------- derived

    def compute(self) -> Dict[str, Any]:
        results: Dict[str, Any] = {"metric_version": self.metric_version, "threshold": self.threshold}
        for bucket, counts in sorted(self._buckets.items()):
            results[bucket] = self._derive_bucket(counts)
        return results

    def _derive_bucket(self, counts: Dict[str, Any]) -> Dict[str, Any]:
        pixel = counts["pixel"]

        def ratio(numerator: float, denominator: float) -> Optional[float]:
            return numerator / denominator if denominator else None

        out: Dict[str, Any] = {
            "sample_count": counts["sample_count"],
            "positive_count": _scalar(pixel.get("positive_count")),
            "pred_positive_count": _scalar(pixel.get("pred_positive_count")),
            "true_positive": _scalar(pixel.get("true_positive")),
            "false_positive": _scalar(pixel.get("false_positive")),
            "false_negative": _scalar(pixel.get("false_negative")),
        }
        tp, fp, fn = out["true_positive"], out["false_positive"], out["false_negative"]
        out["precision"] = ratio(tp, tp + fp)
        out["recall"] = ratio(tp, tp + fn)
        out["f1"] = ratio(2 * tp, 2 * tp + fp + fn)
        for bins in (1, 2):
            tol_p = _scalar(pixel.get(f"precision_tolerance_tp_{bins}bin"))
            tol_r = _scalar(pixel.get(f"recall_tolerance_tp_{bins}bin"))
            out[f"precision@{bins}bin"] = ratio(tol_p, out["pred_positive_count"])
            out[f"recall@{bins}bin"] = ratio(tol_r, out["positive_count"])
            p_, r_ = out[f"precision@{bins}bin"], out[f"recall@{bins}bin"]
            out[f"f1@{bins}bin"] = (
                2 * p_ * r_ / (p_ + r_) if (p_ is not None and r_ is not None and p_ + r_ > 0) else None
            )
        out["exact_to_tolerant_f1_gap@2bin"] = (
            (out["f1"] - out["f1@2bin"])
            if (out["f1"] is not None and out["f1@2bin"] is not None)
            else None
        )

        if counts["h0_sample_count"]:
            out["h0_sample_count"] = counts["h0_sample_count"]
            out["h0_sample_far"] = counts["h0_any_detection_count"] / counts["h0_sample_count"]
            out["h0_false_component_per_hit_sample"] = (
                counts["h0_component_sum"] / counts["h0_component_count"]
                if counts["h0_component_count"]
                else 0.0
            )
            out["h0_prob_max_mean"] = counts["h0_prob_max_sum"] / counts["h0_sample_count"]
            out["h0_topk_prob_mean"] = counts["h0_topk_prob_sum"] / counts["h0_sample_count"]
        if "width_histogram" in pixel:
            histogram = pixel["width_histogram"]
            # Accept both live tensors and lists restored from JSON counts.
            out["predicted_width_histogram"] = (
                histogram.tolist() if isinstance(histogram, torch.Tensor) else [float(v) for v in histogram]
            )
        out["masked_positive_count"] = _scalar(pixel.get("masked_positive_count"))
        return out


def _scalar(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        return float(value.item())
    return float(value)


def _pad_row(mask: Tensor) -> Tensor:
    """Pad a [F] boolean row with False sentinels on both ends."""
    return torch.cat([torch.zeros(1, dtype=torch.bool), mask.bool(), torch.zeros(1, dtype=torch.bool)])
