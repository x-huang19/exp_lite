from copy import deepcopy

import torch

from src.model.direct_line_report_context import SameFrameReportResidual, sample_decoder


def test_decoder_sampling_keeps_time_and_clamps_frequency():
    spectrum = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 3)
    centers = torch.tensor([[[29., 31.5], [31.25, 33.]]])
    expected = torch.tensor([[[[0., 6.], [4.5, 10.5]], [[1.25, 7.25], [5., 11.]]]])
    assert torch.equal(sample_decoder(spectrum, centers), expected)


def test_only_same_frame_head_reads_peer():
    torch.manual_seed(42)
    own = SameFrameReportResidual(2, same_frame=False)
    peer = deepcopy(own)
    peer.same_frame = True
    features = torch.zeros(2, 3, 4, 96)
    centers = torch.full((2, 3, 4), 35.)
    local = torch.zeros(2, 3, 4, 2)
    for head in (own, peer):
        assert torch.equal(head(features, centers, local), torch.zeros_like(centers))
        head.output.weight.data[:, 32:] = torch.arange(32) / 32
    changed = local.clone()
    changed[0, 1, 2] = torch.tensor([1., -2.])
    effects = [head(features, centers, changed) - head(features, centers, local) for head in (own, peer)]
    assert effects[0][0, 0, 2] == 0
    assert effects[1][0, 0, 2].abs() > 1e-5
    for effect in effects:
        assert effect[1].count_nonzero() == 0
        assert effect[0, :, [0, 1, 3]].count_nonzero() == 0
