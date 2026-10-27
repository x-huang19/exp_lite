import torch

from src.module.PGLGNet import PhysicsInputAdapter


def test_raw_minmax_preserves_equalized_and_handles_constant_frames():
    x = torch.tensor([[[[1., 2., 3.], [4., 4., 4.]]]])
    old = PhysicsInputAdapter(True, 'raw_plus_equalized')
    new = PhysicsInputAdapter(True, 'raw_plus_equalized', raw_minmax=True)
    baseline = old(x)
    output = new(x)
    assert torch.equal(baseline[:, :1], x)
    assert torch.equal(output[:, 1:], baseline[:, 1:])
    assert torch.equal(output[:, 0], torch.tensor([[[0., .5, 1.], [0., 0., 0.]]]))
    assert output.shape == baseline.shape == (1, 2, 2, 3)
    assert torch.isfinite(output).all()
