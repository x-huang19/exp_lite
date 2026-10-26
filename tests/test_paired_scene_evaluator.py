import json

import torch

from src.metrics.evaluation_adapters import (
    SegmentationEvaluationAdapter,
    load_track_manifest,
    normalize_evaluation_metadata,
)
from src.metrics.paired_scene_evaluator import PairedSceneEvaluator


def _line(component_id, freq, active, weak=None, off=None, role="target", neighbor_group_id=-1):
    length = len(active)
    return {
        "component_id": component_id,
        "role": role,
        "neighbor_group_id": neighbor_group_id,
        "f_emit_hz": [freq] * length,
        "active": active,
        "weak": weak or [False] * length,
        "true_off": off or [False] * length,
        "unknown": [False] * length,
        "boundary": [False] * length,
    }


def test_paired_scene_metrics_keep_weak_off_and_neighbor_separate():
    # One weak segment is detected, and a broad prediction spans the weak
    # line plus its stronger neighbor. It receives one component match only.
    logits = torch.full((1, 6, 24), -8.0)
    logits[0, 0:3, 5] = 8.0
    logits[0, 3:6, 5:11] = 8.0
    meta = {
        "scene_id": "s1",
        "pair_id": "p1",
        "variant": "C",
        "target_component_id": 1,
        "line_tracks": [
            {
                **_line(1, 5, [True] * 6, [False, True, True, True, True, True], neighbor_group_id=7),
                "weak_snr_db": [-24.0] * 6,
                "fade": [False, True, True, True, True, False],
            },
            _line(2, 10, [True] * 6, role="background_neighbor", neighbor_group_id=7),
            _line(3, 17, [False] * 6, off=[False, False, False, True, True, True]),
        ],
    }
    evaluator = PairedSceneEvaluator(threshold=0.5)
    evaluator.update(logits, [meta])
    result = evaluator.compute()["overall"]
    assert result["weak_segment_recall"] == 1.0
    assert result["off_false_fill_frames"] == 0
    assert result["unmatched_line_frame_ratio"] == 0.5
    assert result["weak_strong_neighbor_merge_ratio"] == 0.6
    assert result["strong_neighbor_recall"] == 0.0
    assert result["weak_matched_width_bins"] == 4.0  # two width-1 + three width-6 hits
    conditions = evaluator.compute()["by_condition"]
    assert conditions["weak_snr_db"]["(-25,-20]"]["scene_count"] == 1
    assert conditions["fade_frames"]["4"]["scene_count"] == 1
    assert conditions["neighbor_spacing_hz"]["4"]["scene_count"] == 1
    assert conditions["collision"]["no"]["scene_count"] == 1
    row = evaluator.compute()["scenes"][0]
    assert row["pair_id"] == "p1" and row["frequency_matched_line_frames"] == 6
    assert row["line_frames"] == 12 and row["weak_segment_count"] == 1
    assert row["strong_neighbor_frames"] == 6 and row["weak_matched_width_count"] == 5


def test_metadata_aliases_and_offline_manifest_loading(tmp_path):
    normalized = normalize_evaluation_metadata({"snr": -20, "track_types": ["linear", "constant"]})
    assert normalized["requested_snr_db"] == -20
    assert normalized["track_type"] == "constant+linear"

    path = tmp_path / "tracks.jsonl"
    path.write_text(json.dumps({"scene_id": "s2", "line_tracks": []}) + "\n", encoding="utf-8")
    assert "s2" in load_track_manifest(str(path))

    logits = torch.zeros((1, 4, 8))
    adapter = SegmentationEvaluationAdapter(
        paired_evaluator=PairedSceneEvaluator(), track_manifest_path=str(path)
    )
    batch = type("Batch", (), {
        "ground_truth": torch.zeros_like(logits),
        "valid_mask": torch.ones_like(logits),
        "is_noise_only": torch.tensor([True]),
        "metadata": [{"scene_id": "s2"}],
    })()
    adapter.update_from_batch({"seg": logits}, batch)
    assert adapter.compute()["overall"]["sample_count"] == 1
