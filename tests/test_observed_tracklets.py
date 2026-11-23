import numpy as np
import torch

from scripts.observed_tracklet_control import short_segments
from scripts.single_band_recovery_recipe import scene_requests
from scripts.single_band_scale_evaluate_fast import bounded_link
from src.model.observed_tracklets import ObservedTracklets, Segments, assign_ids, association_loss, association_targets


def test_nine_queries_keep_all_cells_including_tied_frequencies():
    hz = np.tile(np.arange(30, 42, dtype=np.float32), (14, 1))
    hz[:, 8] = hz[:, 7]
    prob = np.zeros_like(hz)
    prob[:3, :9] = 1.
    prob[9:, :9] = 1.
    segments = short_segments(hz, prob)
    expected = bounded_link([row[mask > .96] for row, mask in zip(hz, prob)])
    np.testing.assert_equal(segments.hz, expected)
    assert segments.cells.shape == (18, 14)
    scores = torch.zeros((18, 19))
    scores[torch.arange(9) + 9, torch.arange(9)] = 2
    out = assign_ids(segments, scores)
    assert out.cells.shape == (9, 14)
    for t, row in enumerate(prob):
        cells = out.cells[:, t]
        np.testing.assert_array_equal(np.sort(cells[cells >= 0]), np.flatnonzero(row))
    assert np.isnan(out.hz[:, 3:9]).all()


def test_mixed_fragments_missing_history_and_nonconsecutive_ids():
    tracks = np.array([[30., 30., np.nan, np.nan], [np.nan, np.nan, 30., 30.],
                       [31., 30., np.nan, np.nan], [np.nan, np.nan, 31., np.nan]])
    f = np.tile([[30.], [31.]], (1, 4))
    active = np.ones_like(f, dtype=bool)
    sample = dict(physical_id=np.array([9, 5]), f_hz=f, activity=active,
                  position_valid=active.copy(), attribution_valid=active.copy(),
                  position_interval_hz=np.stack((f, f), axis=-1))
    cells = np.where(np.isfinite(tracks), np.nan_to_num(tracks) - 30, -1).astype(int)
    segments = Segments(cells, tracks)
    owners, target = association_targets(segments, sample, .75)
    assert owners.tolist() == [9, 9, -1, 5]
    assert np.argwhere(target).tolist() == [[0, 4], [1, 0]]
    torch.manual_seed(42)
    head = ObservedTracklets(3, 2)
    scores = head(segments, torch.randn(3, 4, 2), torch.randn(2, 4, 2), torch.ones(4, 2))
    loss = association_loss(scores, owners, target)
    loss.backward()
    assert torch.isfinite(loss) and head.relative[0].weight.grad.abs().sum() > 0
    sample["position_valid"][1, 2] = False
    sample["position_interval_hz"][1, 2] = [29.5, 31.5]
    sample["attribution_valid"][0, 3] = False
    assert association_targets(segments, sample, .75)[0][1] == -1


def test_empty_input_and_wide_recipe():
    hz = np.zeros((8, 10), dtype=np.float32)
    segments = short_segments(hz, hz)
    head = ObservedTracklets(3, 2)
    logits = head(segments, torch.randn(3, 8, 10), torch.randn(2, 8, 10), torch.zeros(8, 10))
    assert logits.shape == (0, 1) and assign_ids(segments, logits).cells.shape == (0, 8)
    for wide, maximum in [(False, 4), (True, 9)]:
        plan = list(scene_requests("train", [26133001], wide_counts=wide))
        assert {r["line_count"] for r in plan} == set(range(maximum + 1))
        assert all(len(r["extra_lines"]) == max(r["line_count"] - 2, 0) for r in plan)
