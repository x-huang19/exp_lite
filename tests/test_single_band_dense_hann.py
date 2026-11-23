import numpy as np
import torch
from torch import nn

from scripts.single_band_dense_evaluate import false_point_floor
from scripts.single_band_frame_detection import evaluate, match_frame
from src.model.single_band_dense_hann import DenseHannReadout, dense_hann_candidates, dense_hann_loss
from src.model.single_band_dense_hann import paper_center_loss


def test_paper_center_gradient_keeps_two_centers_and_ignores_uncertain_cells():
    grid = torch.arange(30, 39)
    freq = torch.tensor([[[31., 31.], [32., 32.], [35., 35.]]]).expand(2, -1, -1)
    pos_valid = torch.ones_like(freq, dtype=torch.bool)
    pos_valid[:, 2] = False
    interval = freq[..., None] + torch.tensor([-.8, .8])
    valid = torch.ones(2, 2, len(grid), dtype=torch.bool)
    valid[..., -1] = False
    batch = dict(activity=torch.ones_like(pos_valid), position_valid=pos_valid, valid=valid,
                 position_interval_hz=interval, native_background_unknown=torch.tensor([False, True]))
    logits = torch.zeros_like(valid, dtype=torch.float, requires_grad=True)
    paper_center_loss(logits, batch, grid, freq.round()[..., None] == grid).backward()
    grad = logits.grad
    assert (grad[..., 1:3] < 0).all()  # two true centers survive even when adjacent
    assert grad[0, 0, 3] > grad[0, 0, 4] > 0  # the edge cell at 34 is a known negative
    assert (grad[0, :, 5] == 0).all() and (grad[..., -1] == 0).all()
    assert (grad[1, :, 3:] == 0).all() and (grad[1, :, 0] == 0).all()


def test_readout_keeps_adjacent_and_six_distinct_sub_bin_centers():
    class Backbone(nn.Module):
        decoder = nn.Identity()
        decoder.out_channels = 2

        def forward(self, sample, return_decoder_features=False):
            assert return_decoder_features
            return {"decoder_features": sample.expand(-1, 2, -1, -1)}

    model = DenseHannReadout(Backbone())
    out = model(torch.zeros(1, 1, 256, 256))
    assert out["shape_logits"].shape == (1, 17, 256, 256)
    bins = torch.tensor([0, 70, 71, 116, 224, 255])
    offset = torch.tensor([0., -.23, .31, .19, -.27, 0.])
    out["center_logits"] = torch.full_like(out["center_logits"], -4.)
    out["center_logits"][0, 0, bins] = 4.
    out["offset_logits"] = torch.zeros_like(out["offset_logits"])
    out["offset_logits"][0, 0, bins] = torch.atanh(offset * 2)
    hz, score = dense_hann_candidates(out)
    candidates = hz[0, score[0, :, 0] > .5, 0]
    truth = bins + 30. + offset
    torch.testing.assert_close(candidates, truth)
    assert match_frame(abs(truth[:, None] - candidates).numpy()).tolist() == list(range(6))


def test_hann_and_offsets_respect_unknown_and_same_cell_occupancy():
    freq = torch.tensor([[[80.2, 80.2], [81.27, 80.27], [95., 95.]]]).expand(2, -1, -1)
    valid = torch.tensor([[[True, True], [True, True], [False, False]]]).expand_as(freq)
    limits = freq[..., None] + torch.tensor([-.5, .5])
    h = torch.zeros(*freq.shape, 17)
    h[..., 8] = 1.
    parts = dict(f_hz=freq, activity=torch.ones_like(valid), position_valid=valid,
                 position_interval_hz=limits, native_background_unknown=torch.tensor([False, True]),
                 shape_valid=torch.ones_like(valid), anchor=torch.ones_like(valid), h=h,
                 band_start_hz=freq.round() - 8)
    out = dict(center_logits=torch.zeros(2, 2, 256, requires_grad=True),
               offset_logits=torch.zeros(2, 2, 256, requires_grad=True),
               shape_logits=torch.zeros(2, 17, 2, 256, requires_grad=True))
    loss = dense_hann_loss(out, parts)
    assert torch.isfinite(loss)
    loss.backward()
    score = out["center_logits"].grad
    assert (score[:, 0, 50:52] < 0).all()
    assert (score[:, 1, 50] == 0).all()
    assert (score[:, :, 65] == 0).all()
    assert (score[0, :, 150] > 0).all() and (score[1, :, 150] == 0).all()
    assert (out["offset_logits"].grad[:, 0, 50:52] < 0).all()
    assert (out["offset_logits"].grad[:, 1, 50] == 0).all()
    assert (out["offset_logits"].grad[:, :, 65] == 0).all()
    assert (out["shape_logits"].grad[:, 8, :, 65] < 0).all()
    assert np.isfinite(out["shape_logits"].grad.numpy()).all()


def test_known_false_point_floor_preserves_exact_threshold_and_gated_counts():
    record = dict(key="scene", background="synthetic", request=dict(line_count=1, group="single"))
    present = np.zeros((1, 256), dtype=bool)
    present[0, 0] = True
    sample = dict(f_hz=np.full((1, 256), 100.), activity=present, position_valid=present,
                  position_interval_hz=np.zeros((1, 256, 2)), native_background_unknown=False)
    hz = np.full((5, 256), np.nan, dtype=np.float32)
    probability = np.zeros_like(hz)
    hz[:, 0] = [100., 100.4, 50., 60., 70.]
    probability[:, 0] = [.9, .72, .8, .6, .6]
    records, samples, predictions = [record], [sample], [(hz, probability)]
    cap = 1
    floor = false_point_floor(records, samples, predictions, cap)
    assert floor == float(np.float32(.6))
    full, _ = evaluate(records, samples, predictions, cap=cap)
    bounded, _ = evaluate(records, samples, predictions, cap=cap, floor=floor)
    assert full["threshold"] == bounded["threshold"]
    assert full["overall"] == bounded["overall"]
    assert full["isolated"] == bounded["isolated"]
