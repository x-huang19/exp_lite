"""Canonical bridge from any model family's forward output to the unified
count-based evaluator (trajlg-evaluation-harness E1/E3 adapters).

Every family (FreqLineNetV3, PGLGNet/BiEGPGLGNetLite, BiEGTrajLGNet) returns
a dict whose ``seg`` entry holds raw logits. The adapter is the ONLY place
that knows how to turn ``outputs`` + ``SpecLineDataBatch`` into an evaluator
update, so post-processing, thresholding, and mask alignment are identical
for every comparison:

- seg logits are passed through untouched (no sigmoid here);
- ``ground_truth`` is the supervision target;
- ``valid_mask`` / ``is_noise_only`` flow straight into the evaluator;
- per-sample ``metadata`` entries are mapped to deterministic bucket keys
  (default: ``snr=<v>`` and ``track=<track_type>`` when present). Samples of
  a mixed-metadata batch are grouped and evaluated per bucket so counts land
  in exactly one bucket each plus ``overall``.
"""

import json
import os
from typing import Any, Dict, Iterable, List, Optional

import torch

from src.metrics.unified_evaluator import METRIC_VERSION, UnifiedSegmentationEvaluator


DEFAULT_BUCKET_FIELDS = (("snr", "snr"), ("track_type", "track"))


class SegmentationEvaluationAdapter:
    """Feed model outputs + batches into a UnifiedSegmentationEvaluator."""

    def __init__(
        self,
        evaluator: Optional[UnifiedSegmentationEvaluator] = None,
        seg_key: str = "seg",
        bucket_fields: Optional[Iterable] = None,
    ):
        self.evaluator = evaluator or UnifiedSegmentationEvaluator()
        self.seg_key = str(seg_key)
        self.bucket_fields = tuple(bucket_fields) if bucket_fields is not None else DEFAULT_BUCKET_FIELDS

    # ------------------------------------------------------------- update

    def update_from_batch(self, outputs: Any, batch: Any, extra_bucket_keys: Optional[Iterable[str]] = None) -> None:
        """One validation batch. Group samples by metadata bucket first."""
        logits = self._extract_seg(outputs)
        # Align every graded tensor to the logits' device so callers can keep
        # batches on CPU while the model runs on accelerator hardware.
        device = logits.device
        target = getattr(batch, "ground_truth")
        target = target.to(device) if isinstance(target, torch.Tensor) else target
        valid_mask = getattr(batch, "valid_mask", None)
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.to(device)
        is_noise_only = getattr(batch, "is_noise_only", None)
        if isinstance(is_noise_only, torch.Tensor):
            is_noise_only = is_noise_only.to(device)
        metadata_list = getattr(batch, "metadata", None) or [{} for _ in range(logits.shape[0])]

        extras = tuple(sorted(extra_bucket_keys or []))
        groups: Dict[tuple, List[int]] = {}
        for index, meta in enumerate(metadata_list):
            groups.setdefault(self._bucket_keys_for_metadata(meta) + extras, []).append(index)

        for bucket_keys, indices in sorted(groups.items()):
            index_tensor = torch.tensor(indices, dtype=torch.long)
            self.evaluator.update(
                logits[index_tensor],
                target[index_tensor],
                valid_mask=valid_mask[index_tensor] if valid_mask is not None else None,
                is_noise_only=is_noise_only[index_tensor] if is_noise_only is not None else None,
                bucket_keys=list(bucket_keys),
            )

    def _bucket_keys_for_metadata(self, metadata: Dict[str, Any]) -> tuple:
        keys = []
        for source_field, prefix in self.bucket_fields:
            value = metadata.get(source_field)
            if value is not None:
                keys.append(f"{prefix}={value}")
        return tuple(sorted(keys))

    def _extract_seg(self, outputs: Any) -> torch.Tensor:
        if isinstance(outputs, dict):
            if self.seg_key not in outputs:
                raise KeyError(f"model outputs missing {self.seg_key!r}: {sorted(outputs)[:8]}")
            return outputs[self.seg_key]
        return outputs  # bare-tensor fallback keeps standalone inference usable

    # ------------------------------------------------- persistence (E4 seed)

    def state(self) -> Dict[str, Any]:
        return self.evaluator.state()

    def compute(self) -> Dict[str, Any]:
        return self.evaluator.compute()


def state_to_json_safe(state: Any) -> Any:
    if isinstance(state, torch.Tensor):
        return state.detach().cpu().tolist()
    if isinstance(state, dict):
        return {str(key): state_to_json_safe(value) for key, value in sorted(state.items(), key=lambda kv: str(kv[0]))}
    if isinstance(state, (list, tuple)):
        return [state_to_json_safe(item) for item in state]
    if isinstance(state, float):
        return state
    return state


def save_counts(path: str, state: Dict[str, Any], provenance: Optional[Dict[str, Any]] = None) -> None:
    """Persist raw mergeable counts (+ provenance header) as JSON."""
    payload = {
        "metric_version": METRIC_VERSION,
        "provenance": provenance or {},
        "counts": state_to_json_safe(state),
    }
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp_path = f"{path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    os.replace(tmp_path, path)


def load_counts(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)
