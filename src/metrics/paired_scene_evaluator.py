"""Per-component metrics for paired v4 line scenes.

The segmentation evaluator remains the source of pixel metrics. This module
adds the physical-track questions that a pixel score cannot answer.
"""

from __future__ import annotations

from collections import defaultdict
import math
from typing import Any, Dict, Iterable, List, Optional

import torch

from src.loss.trajectory_correlation_loss import is_target_track


_RAW_LAGS = (-32, -16, -8, -4, 4, 8, 16, 32)


def _sequence(track: Dict[str, Any], name: str, length: int, default: Any) -> List[Any]:
    values = track.get(name)
    if values is None:
        return [default] * length
    if isinstance(values, torch.Tensor):
        values = values.detach().cpu().tolist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, (list, tuple)):
        return [values] * length
    if len(values) != length:
        raise ValueError(f"line_tracks.{name} length {len(values)} != scene frames {length}")
    return list(values)


def _runs(row: torch.Tensor, threshold: float) -> List[Dict[str, float]]:
    selected = torch.nonzero(row > threshold, as_tuple=False).flatten()
    if selected.numel() == 0:
        return []
    result = []
    start = previous = int(selected[0])
    for value in selected[1:].tolist():
        value = int(value)
        if value != previous + 1:
            lo, hi = start, previous
            peak = lo + int(torch.argmax(row[lo : hi + 1]))
            result.append({"lo": float(lo), "hi": float(hi), "center": float(peak)})
            start = value
        previous = value
    lo, hi = start, previous
    peak = lo + int(torch.argmax(row[lo : hi + 1]))
    result.append({"lo": float(lo), "hi": float(hi), "center": float(peak)})
    return result


def _match(truth: List[float], predictions: List[Dict[str, float]], tolerance: float):
    """Maximum-cardinality one-to-one matching, preferring closer candidates."""
    edges = [
        sorted(
            (abs(pred["center"] - frequency), pred_index)
            for pred_index, pred in enumerate(predictions)
            if abs(pred["center"] - frequency) <= tolerance
        )
        for frequency in truth
    ]
    pred_to_truth: Dict[int, int] = {}

    def augment(truth_index: int, seen: set[int]) -> bool:
        for _, pred_index in edges[truth_index]:
            if pred_index in seen:
                continue
            seen.add(pred_index)
            previous = pred_to_truth.get(pred_index)
            if previous is None or augment(previous, seen):
                pred_to_truth[pred_index] = truth_index
                return True
        return False

    for truth_index in range(len(truth)):
        augment(truth_index, set())
    truth_to_pred = {truth_index: pred_index for pred_index, truth_index in pred_to_truth.items()}
    return truth_to_pred


def _empty_counts() -> Dict[str, Any]:
    return {
        "scene_count": 0,
        "line_frames": 0,
        "matched_line_frames": 0,
        "weak_frames": 0,
        "weak_hits": 0,
        "strong_neighbor_hits": 0,
        "strong_neighbor_frames": 0,
        "weak_matched_width_sum": 0,
        "weak_matched_width_count": 0,
        "weak_segments": 0,
        "weak_segment_hits": 0,
        "weak_longest_gap_sum": 0,
        "weak_longest_gap_max": 0,
        "weak_track_count": 0,
        "center_error_hz": [],
        "unmatched_line_frames": 0,
        "weak_neighbor_conflicts": 0,
        "weak_neighbor_merge_frames": 0,
        "weak_neighbor_frames": 0,
        "off_frames": 0,
        "off_false_fill_frames": 0,
        "onset_error_frames": [],
        "end_error_frames": [],
        "ignored_frames": 0,
        "track_frames": 0,
        "collision_line_frames": 0,
        "eligible_collision_line_frames": 0,
        "lag_valid": {lag: 0 for lag in _RAW_LAGS},
        "lag_covered": {lag: 0 for lag in _RAW_LAGS},
    }


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    return float(numerator) / float(denominator) if denominator else None


class PairedSceneEvaluator:
    """Accumulate line-level outcomes from logits and v4 per-line metadata.

    ``line_tracks`` uses actual radiated ``f_emit_hz`` with per-frame
    ``active``, ``weak``, ``true_off``, ``unknown`` and ``boundary`` masks.
    Each connected predicted run in one frame is one candidate, so a wide run
    cannot receive credit for two physical components.
    """

    def __init__(self, threshold: float = 0.5, tolerance_hz: float = 2.0, max_offset_hz: float = 6.0):
        self.threshold = float(threshold)
        self.tolerance_hz = float(tolerance_hz)
        self.max_offset_hz = float(max_offset_hz)
        self.reset()

    def reset(self) -> None:
        self._counts: Dict[str, Dict[str, Any]] = {"overall": _empty_counts()}
        self._condition_counts: Dict[str, Dict[str, Dict[str, Any]]] = {}
        self._scene_rows: List[Dict[str, Any]] = []

    def update(self, logits: torch.Tensor, metadata: Iterable[Dict[str, Any]]) -> None:
        scores = torch.as_tensor(logits).detach().float().cpu()
        if scores.ndim == 4:
            if scores.shape[1] != 1:
                raise ValueError(f"expected one segmentation channel, got {tuple(scores.shape)}")
            scores = scores[:, 0]
        if scores.ndim != 3:
            raise ValueError(f"expected logits [B,T,F] or [B,1,T,F], got {tuple(scores.shape)}")
        metadata = list(metadata)
        if len(metadata) != scores.shape[0]:
            raise ValueError("metadata count must equal logits batch size")
        for sample, meta in zip(scores, metadata):
            if not meta or not meta.get("line_tracks"):
                continue
            frame_count = sample.shape[0]
            variant = str(meta.get("variant", "unknown"))
            counts = self._counts.setdefault(variant, _empty_counts())
            sample_counts = self._evaluate_scene(sample, meta)
            self._merge(counts, sample_counts)
            self._merge(self._counts["overall"], sample_counts)
            conditions = self._scene_conditions(meta, sample_counts)
            for dimension, value in conditions.items():
                groups = self._condition_counts.setdefault(dimension, {})
                self._merge(groups.setdefault(value, _empty_counts()), sample_counts)
            scene_metrics = self._summarize(sample_counts)
            self._scene_rows.append({
                "scene_id": meta.get("scene_id"),
                "pair_id": meta.get("pair_id"),
                "target_component_id": meta.get("target_component_id"),
                "variant": variant,
                "conditions": conditions,
                "weak_segment_recall": scene_metrics["weak_segment_recall"],
                "weak_segment_hits": sample_counts["weak_segment_hits"],
                "weak_segment_count": sample_counts["weak_segments"],
                "weak_frame_recall": scene_metrics["weak_frame_recall"],
                "weak_hits": sample_counts["weak_hits"],
                "weak_frames": sample_counts["weak_frames"],
                "frequency_mae_hz": scene_metrics["frequency_mae_hz"],
                "frequency_error_p95_hz": scene_metrics["frequency_error_p95_hz"],
                "frequency_error_sum_hz": sum(sample_counts["center_error_hz"]),
                "frequency_matched_line_frames": len(sample_counts["center_error_hz"]),
                "unmatched_line_frame_ratio": scene_metrics["unmatched_line_frame_ratio"],
                "unmatched_line_frames": sample_counts["unmatched_line_frames"],
                "line_frames": sample_counts["line_frames"],
                "weak_strong_neighbor_mismatch_ratio": scene_metrics["weak_strong_neighbor_mismatch_ratio"],
                "weak_neighbor_conflicts": sample_counts["weak_neighbor_conflicts"],
                "weak_neighbor_frames": sample_counts["weak_neighbor_frames"],
                "weak_strong_neighbor_merge_ratio": scene_metrics["weak_strong_neighbor_merge_ratio"],
                "weak_neighbor_merge_frames": sample_counts["weak_neighbor_merge_frames"],
                "off_false_fill_ratio": scene_metrics["off_false_fill_ratio"],
                "off_false_fill_frames": sample_counts["off_false_fill_frames"],
                "off_frames": sample_counts["off_frames"],
                "onset_error_frames_mae": scene_metrics["onset_error_frames_mae"],
                "end_error_frames_mae": scene_metrics["end_error_frames_mae"],
                "timed_lines": scene_metrics["timed_lines"],
                **{name: sample_counts[name] for name in (
                    "strong_neighbor_hits", "strong_neighbor_frames",
                    "weak_matched_width_sum", "weak_matched_width_count")},
            })

    def _evaluate_scene(self, scores: torch.Tensor, metadata: Dict[str, Any]) -> Dict[str, Any]:
        frame_count, _ = scores.shape
        frequency_origin = float(metadata.get('frequency_origin_hz', 0.0))
        tracks = []
        for raw in metadata["line_tracks"]:
            track = dict(raw)
            for field, default in (
                ("f_emit_hz", 0.0), ("active", False), ("weak", False), ("fade", False),
                ("true_off", False), ("unknown", False), ("boundary", False),
                ("weak_snr_db", float("nan")),
            ):
                track[field] = _sequence(track, field, frame_count, default)
            tracks.append(track)

        counts = _empty_counts()
        counts["scene_count"] = 1
        eligible_frames: Dict[int, List[int]] = defaultdict(list)
        weak_missed: Dict[int, List[Optional[bool]]] = defaultdict(list)
        detections_by_track: Dict[int, set[int]] = defaultdict(set)
        for frame in range(frame_count):
            valid_tracks = []
            for track_index, track in enumerate(tracks):
                unknown = bool(track["unknown"][frame])
                boundary = bool(track["boundary"][frame])
                counts["track_frames"] += 1
                counts["ignored_frames"] += int(unknown or boundary)
                if unknown or boundary:
                    if self._is_target(track, metadata):
                        weak_missed[track_index].append(None)
                    continue
                if self._is_target(track, metadata):
                    if not (bool(track["active"][frame]) and bool(track["weak"][frame])):
                        weak_missed[track_index].append(None)
                if bool(track["active"][frame]):
                    valid_tracks.append(track_index)
                    eligible_frames[track_index].append(frame)
            predictions = _runs(torch.sigmoid(scores[frame]), self.threshold)
            for candidate in predictions:
                candidate['center'] += frequency_origin
                candidate['lo'] += frequency_origin
                candidate['hi'] += frequency_origin
            truth_freqs = [float(tracks[index]["f_emit_hz"][frame]) for index in valid_tracks]
            assignment = _match(truth_freqs, predictions, self.tolerance_hz)
            pred_to_truth = {pred_index: truth_index for truth_index, pred_index in assignment.items()}
            matched_prediction_indices = set(pred_to_truth)

            for local_index, track_index in enumerate(valid_tracks):
                track = tracks[track_index]
                weak = bool(track["weak"][frame]) and self._is_target(track, metadata)
                hit = local_index in assignment
                counts["line_frames"] += 1
                counts["matched_line_frames"] += int(hit)
                counts["unmatched_line_frames"] += int(not hit)
                if track.get("role") == "background_neighbor":
                    counts["strong_neighbor_frames"] += 1
                    counts["strong_neighbor_hits"] += int(hit)
                if hit:
                    candidate = predictions[assignment[local_index]]
                    error = abs(candidate["center"] - truth_freqs[local_index])
                    counts["center_error_hz"].append(error)
                    detections_by_track[track_index].add(frame)
                if weak:
                    counts["weak_frames"] += 1
                    counts["weak_hits"] += int(hit)
                    if hit:
                        counts["weak_matched_width_sum"] += candidate["hi"] - candidate["lo"] + 1
                        counts["weak_matched_width_count"] += 1
                    weak_missed[track_index].append(not hit)
            for track_index, track in enumerate(tracks):
                if self._is_target(track, metadata) and not bool(track["unknown"][frame]) and not bool(track["boundary"][frame]):
                    if any(
                        abs(candidate["center"] - float(track["f_emit_hz"][frame])) <= self.tolerance_hz
                        for candidate in predictions
                    ):
                        detections_by_track[track_index].add(frame)

            # One-to-one false-fill count for truly off targets. Other active
            # detections are removed first, so a neighboring real line is not
            # called an invented off line.
            off_tracks = [
                track_index for track_index, track in enumerate(tracks)
                if bool(track["true_off"][frame]) and not bool(track["unknown"][frame])
                and not bool(track["boundary"][frame])
            ]
            off_truth = [float(tracks[index]["f_emit_hz"][frame]) for index in off_tracks]
            unmatched_predictions = [
                candidate for candidate_index, candidate in enumerate(predictions)
                if candidate_index not in matched_prediction_indices
            ]
            off_assignment = _match(off_truth, unmatched_predictions, self.tolerance_hz)
            counts["off_frames"] += len(off_tracks)
            counts["off_false_fill_frames"] += len(off_assignment)

            weak_targets = [
                (index, float(track["f_emit_hz"][frame])) for index, track in enumerate(tracks)
                if self._is_target(track, metadata) and bool(track["active"][frame])
                and bool(track["weak"][frame]) and not bool(track["unknown"][frame])
                and not bool(track["boundary"][frame])
            ]
            strong_neighbors = [
                (float(track["f_emit_hz"][frame]), track.get("neighbor_group_id", -1)) for track in tracks
                if track.get("role") == "background_neighbor" and bool(track["active"][frame])
                and not bool(track["unknown"][frame]) and not bool(track["boundary"][frame])
            ]
            for local_index, (track_index, target_frequency) in enumerate(weak_targets):
                neighbor_group = tracks[track_index].get("neighbor_group_id", -1)
                related_neighbors = [
                    (frequency, group) for frequency, group in strong_neighbors
                    if neighbor_group >= 0 and group == neighbor_group
                ]
                if not related_neighbors:
                    continue
                counts["weak_neighbor_frames"] += 1
                matched_local = next((i for i, idx in enumerate(valid_tracks) if idx == track_index), None)
                if matched_local is not None and matched_local in assignment:
                    candidate = predictions[assignment[matched_local]]
                    nearest_strong = min(abs(candidate["center"] - freq) for freq, _ in related_neighbors)
                    if nearest_strong + 1e-6 < abs(candidate["center"] - target_frequency):
                        counts["weak_neighbor_conflicts"] += 1
                elif any(
                    abs(candidate["center"] - strong_frequency) <= self.tolerance_hz
                    for candidate in predictions for strong_frequency, _ in related_neighbors
                ):
                    counts["weak_neighbor_conflicts"] += 1
                # A single predicted interval spanning a weak target and its
                # strong neighbor is an explicit merge, even though it can
                # receive at most one match above.
                if any(
                    candidate["lo"] <= target_frequency <= candidate["hi"]
                    and candidate["lo"] <= strong_frequency <= candidate["hi"]
                    for candidate in predictions for strong_frequency, _ in related_neighbors
                ):
                    counts["weak_neighbor_merge_frames"] += 1

        # Longest weak miss interval and onset/end displacement are per line.
        for track_index, missed in weak_missed.items():
            longest = current = 0
            segment_has_hit = False
            segment_open = False
            for is_missed in missed:
                if is_missed is None:
                    if segment_open:
                        counts["weak_segments"] += 1
                        counts["weak_segment_hits"] += int(segment_has_hit)
                    current = 0
                    segment_has_hit = False
                    segment_open = False
                    continue
                segment_open = True
                current = current + 1 if is_missed else 0
                longest = max(longest, current)
                segment_has_hit |= not is_missed
            if segment_open:
                counts["weak_segments"] += 1
                counts["weak_segment_hits"] += int(segment_has_hit)
            counts["weak_longest_gap_sum"] += longest
            counts["weak_longest_gap_max"] = max(counts["weak_longest_gap_max"], longest)
            counts["weak_track_count"] += int(any(value is not None for value in missed))

        for track_index, frames in eligible_frames.items():
            if not frames:
                continue
            found = detections_by_track.get(track_index, [])
            if found:
                expected_start, expected_end = min(frames), max(frames)
                counts["onset_error_frames"].append(min(found) - expected_start)
                counts["end_error_frames"].append(max(found) - expected_end)

        # Count actual L3-cell collisions and true correspondence coverage
        # within the fixed +/-6 Hz search domain (raw-frame lag convention).
        for frame in range(frame_count):
            active = [
                track for track in tracks if bool(track["active"][frame])
                and not bool(track["unknown"][frame]) and not bool(track["boundary"][frame])
            ]
            coarse_cells = [int((float(track["f_emit_hz"][frame])-frequency_origin) // 2.0) for track in active]
            collisions = {cell for cell in coarse_cells if coarse_cells.count(cell) > 1}
            counts["eligible_collision_line_frames"] += len(active)
            counts["collision_line_frames"] += sum(cell in collisions for cell in coarse_cells)
        for lag in _RAW_LAGS:
            for track in tracks:
                active = track["active"]
                unknown = track["unknown"]
                boundary = track["boundary"]
                frequencies = track["f_emit_hz"]
                for frame in range(frame_count):
                    source = frame + lag
                    if source < 0 or source >= frame_count:
                        continue
                    if not (bool(active[frame]) and bool(active[source])):
                        continue
                    if any(bool(values[frame]) or bool(values[source]) for values in (unknown, boundary)):
                        continue
                    counts["lag_valid"][lag] += 1
                    counts["lag_covered"][lag] += int(abs(float(frequencies[source]) - float(frequencies[frame])) <= self.max_offset_hz)

        return counts

    @staticmethod
    def _is_target(track: Dict[str, Any], metadata: Dict[str, Any]) -> bool:
        return is_target_track(track, metadata)

    @classmethod
    def _scene_conditions(cls, metadata: Dict[str, Any], counts: Dict[str, Any]) -> Dict[str, str]:
        """Assign independent, inclusive bins while retaining unclassified scenes."""
        target_id = metadata.get("target_component_id")
        targets = [
            track for track in metadata.get("line_tracks", [])
            if is_target_track(track, metadata)
        ]
        weak_snrs: List[float] = []
        fade_run_max = 0
        spacing_values: List[float] = []
        for track in targets:
            frequency = track.get("f_emit_hz", [])
            length = len(frequency) if hasattr(frequency, "__len__") else 0
            weak = _sequence(track, "weak", length, False)
            active = _sequence(track, "active", length, False)
            unknown = _sequence(track, "unknown", length, False)
            boundary = _sequence(track, "boundary", length, False)
            snr = _sequence(track, "weak_snr_db", length, float("nan"))
            for frame, is_weak in enumerate(weak):
                value = float(snr[frame])
                if is_weak and bool(active[frame]) and not bool(unknown[frame]) and not bool(boundary[frame]) and math.isfinite(value):
                    weak_snrs.append(value)

            fade = _sequence(track, "fade", length, False)
            run = 0
            for frame, is_fade in enumerate(fade):
                usable = bool(is_fade) and not bool(unknown[frame]) and not bool(boundary[frame])
                run = run + 1 if usable else 0
                fade_run_max = max(fade_run_max, run)

            group_id = track.get("neighbor_group_id", -1)
            if group_id >= 0:
                neighbors = [
                    item for item in metadata.get("line_tracks", [])
                    if item.get("role") == "background_neighbor" and item.get("neighbor_group_id", -1) == group_id
                ]
                for neighbor in neighbors:
                    neighbor_freq = _sequence(neighbor, "f_emit_hz", length, float("nan"))
                    neighbor_active = _sequence(neighbor, "active", length, False)
                    for frame, is_weak in enumerate(weak):
                        if is_weak and active[frame] and neighbor_active[frame] and not unknown[frame] and not boundary[frame]:
                            spacing_values.append(abs(float(frequency[frame]) - float(neighbor_freq[frame])))

        mean_snr = sum(weak_snrs) / len(weak_snrs) if weak_snrs else None
        if mean_snr is None:
            snr_bin = "unknown"
        elif mean_snr <= -35:
            snr_bin = "<=-35"
        elif mean_snr <= -30:
            snr_bin = "(-35,-30]"
        elif mean_snr <= -25:
            snr_bin = "(-30,-25]"
        elif mean_snr <= -20:
            snr_bin = "(-25,-20]"
        else:
            snr_bin = ">-20"

        fade_frames = metadata.get("fade_frames", fade_run_max)
        if isinstance(fade_frames, (list, tuple)):
            fade_frames = max((int(value) for value in fade_frames), default=0)
        fade_frames = int(fade_frames)
        fade_bin = str(fade_frames) if fade_frames in (1, 2, 4) else ("0" if fade_frames == 0 else "other")
        if not spacing_values:
            spacing_bin = "none"
        else:
            mean_spacing = sum(spacing_values) / len(spacing_values)
            if mean_spacing <= 1.5:
                spacing_bin = "1"
            elif mean_spacing <= 3.0:
                spacing_bin = "2"
            elif mean_spacing <= 5.0:
                spacing_bin = "4"
            else:
                spacing_bin = "other"
        collision_bin = "yes" if counts["collision_line_frames"] else "no"
        return {
            "weak_snr_db": snr_bin,
            "fade_frames": fade_bin,
            "neighbor_spacing_hz": spacing_bin,
            "collision": collision_bin,
        }

    @staticmethod
    def _merge(target: Dict[str, Any], source: Dict[str, Any]) -> None:
        for key, value in source.items():
            if isinstance(value, dict):
                for subkey, subvalue in value.items():
                    target[key][subkey] += subvalue
            elif isinstance(value, list):
                target[key].extend(value)
            elif key == "weak_longest_gap_max":
                target[key] = max(target[key], value)
            else:
                target[key] += value

    @staticmethod
    def _summarize(counts: Dict[str, Any]) -> Dict[str, Any]:
        center_errors = sorted(counts["center_error_hz"])
        onset = counts["onset_error_frames"]
        end = counts["end_error_frames"]
        return {
            "scene_count": counts["scene_count"],
            "weak_segment_recall": _ratio(counts["weak_segment_hits"], counts["weak_segments"]),
            "weak_frame_recall": _ratio(counts["weak_hits"], counts["weak_frames"]),
            "weak_segment_count": counts["weak_segments"],
            "weak_frame_count": counts["weak_frames"],
            "weak_longest_missed_gap_frames_max": counts["weak_longest_gap_max"],
            "weak_longest_missed_gap_frames_mean": _ratio(counts["weak_longest_gap_sum"], counts["weak_track_count"]),
            "line_frame_recall": _ratio(counts["matched_line_frames"], counts["line_frames"]),
            "strong_neighbor_recall": _ratio(counts["strong_neighbor_hits"], counts["strong_neighbor_frames"]),
            "weak_matched_width_bins": _ratio(counts["weak_matched_width_sum"], counts["weak_matched_width_count"]),
            "frequency_mae_hz": _ratio(sum(center_errors), len(center_errors)),
            "frequency_error_p95_hz": center_errors[min(len(center_errors) - 1, int(0.95 * len(center_errors)))] if center_errors else None,
            "frequency_matched_line_frames": len(center_errors),
            "unmatched_line_frame_ratio": _ratio(counts["unmatched_line_frames"], counts["line_frames"]),
            "weak_strong_neighbor_mismatch_ratio": _ratio(counts["weak_neighbor_conflicts"], counts["weak_neighbor_frames"]),
            "weak_strong_neighbor_merge_ratio": _ratio(counts["weak_neighbor_merge_frames"], counts["weak_neighbor_frames"]),
            "off_false_fill_ratio": _ratio(counts["off_false_fill_frames"], counts["off_frames"]),
            "off_false_fill_frames": counts["off_false_fill_frames"],
            "off_frames": counts["off_frames"],
            "onset_error_frames_mean_signed": _ratio(sum(onset), len(onset)),
            "end_error_frames_mean_signed": _ratio(sum(end), len(end)),
            "onset_error_frames_mae": _ratio(sum(abs(value) for value in onset), len(onset)),
            "end_error_frames_mae": _ratio(sum(abs(value) for value in end), len(end)),
            "timed_lines": len(onset),
            "ignored_line_frame_ratio": _ratio(counts["ignored_frames"], counts["track_frames"]),
            "l3_collision_line_frame_ratio": _ratio(counts["collision_line_frames"], counts["eligible_collision_line_frames"]),
            "lag_coverage_within_search_domain": {
                str(lag): _ratio(counts["lag_covered"][lag], counts["lag_valid"][lag]) for lag in _RAW_LAGS
            },
            "lag_valid_pairs": {str(lag): counts["lag_valid"][lag] for lag in _RAW_LAGS},
        }

    def compute(self) -> Dict[str, Any]:
        return {
            "metric_version": "paired-scene-v2-width-neighbor",
            "threshold": self.threshold,
            "tolerance_hz": self.tolerance_hz,
            "max_offset_hz": self.max_offset_hz,
            "overall": self._summarize(self._counts["overall"]),
            "by_variant": {key: self._summarize(value) for key, value in sorted(self._counts.items()) if key != "overall"},
            "by_condition": {
                dimension: {value: self._summarize(counts) for value, counts in sorted(groups.items())}
                for dimension, groups in sorted(self._condition_counts.items())
            },
            "scenes": list(self._scene_rows),
        }
