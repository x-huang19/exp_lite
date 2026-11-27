import torch
from copy import deepcopy
from torch import nn

from src.model.direct_line_query import DirectLineQuery, readout
from src.model.direct_line_query_owner import RefinedLineQuery, owner_supervision, staged_assignment
from src.model.direct_line_report_context import SameFrameReportResidual, sample_decoder
from src.model.direct_line_report_exactly_one import SpectralReportResidual, sample_profile, temporal_profile


def test_zero_projection_reproduces_report_and_leaves_live_center_gradient():
    torch.manual_seed(42)
    query = DirectLineQuery(3, 32, source_report=True).eval()
    base = nn.Linear(96, 1)
    original_head = SameFrameReportResidual(3, same_frame=True)
    residual = SpectralReportResidual(3, original_head.state_dict())
    with torch.no_grad():
        residual.spectral.weight.normal_(std=.03)
        residual.output.weight.normal_(std=.03)
    decoded = torch.rand(1, 3, 5, 256)
    bands = torch.rand(1, 2, 5, 256)
    with torch.no_grad():
        previous = query(decoded, return_report_features=True)
        hz, _, _ = readout(previous)
        latent = previous["report_features"]
        p = temporal_profile(sample_profile(bands, hz))
        previous["report"] = base(latent).squeeze(-1) + residual(latent, hz, sample_decoder(decoded, hz), p)
    model = RefinedLineQuery(query, deepcopy(base), residual).eval()
    current = model(decoded, bands)
    for expected, actual in zip(readout(previous), readout(current)):
        torch.testing.assert_close(expected, actual, rtol=1e-6, atol=1e-7)
    (current["report"].square().mean() + current["center"].square().mean()).backward()
    assert model.refine.weight.grad.count_nonzero()
    assert model.query.center.weight.grad.count_nonzero()
    assert model.base.weight.grad is None


def test_before_anchor_assignment_has_priority_then_uses_remaining_slot():
    output = dict(instance=torch.zeros(1, 3), state=torch.zeros(1, 3, 4, 3))
    batch = dict(before=torch.tensor([[True, True, False, False]]),
                 common_anchors=torch.zeros(1, 2, 4, dtype=torch.bool))
    reliable = torch.tensor([[[True, True, True, True], [False, False, True, True]]])
    scores = torch.tensor([[
        [[0., 0., 2., 2.], [0., 0., 0., 0.]],
        [[1., 1., 1., 1.], [0., 0., 1., 1.]],
        [[2., 2., 2., 2.], [0., 0., 2., 2.]],
    ]])
    paired, primary = staged_assignment(output, batch, scores, reliable, reliable)
    assert primary.T.tolist() == [[0, 0, 0]]
    assert paired.T.tolist() == [[0, 0, 0], [0, 1, 1]]


def test_owner_competition_pullback_and_unknown_have_separate_gradients():
    # Frame 1 is a same-source competition; 2 needs a center pullback;
    # 3 is unresolved; 4--5 are the two reliable recovery anchors.
    logits = torch.zeros(1, 2, 6, requires_grad=True)
    centers = torch.tensor([[[100., 100., 103., 103., 100., 100.], [100.] * 6]])
    owners = torch.tensor([[[0, 0, -1, -1, 0, 0], [0, 0, 0, -1, -1, -1]]])
    position = torch.ones(1, 2, 1, 6, requires_grad=True)
    before = torch.tensor([[True, False, False, False, False, False]])
    after = torch.tensor([[False, False, False, False, True, True]])
    batch = dict(owner_sources=torch.ones(1, 1, dtype=torch.bool), before=before,
                 after=after, f_hz=torch.full((1, 1, 6), 100.))
    reliable = torch.tensor([[[True, True, True, False, True, True]]])
    (value, support), frames = owner_supervision(
        logits, centers, owners, position, torch.zeros(3, 1, dtype=torch.long), batch, reliable)
    assert support.item() and frames.tolist() == [[1, 1, 1]]
    value.sum().backward()
    assert logits.grad[0, 0, 1] < 0 < logits.grad[0, 1, 1]
    assert logits.grad[:, :, [0, 2, 3, 4, 5]].count_nonzero() == 0
    assert position.grad[0, 0, 0, 2] > 0 and position.grad.count_nonzero() == 1
