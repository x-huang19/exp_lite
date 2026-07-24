import torch

from src.module.blocks.evidence_bounded_residual import EvidenceBoundedResidual


def test_zero_gamma_preserves_local_bottleneck():
    module = EvidenceBoundedResidual(4)
    local = torch.randn(2, 4, 4, 8)
    global_feature = torch.randn_like(local)
    logits = torch.zeros(2, 1, 16, 32)
    output, logs = module(local, global_feature, logits)
    assert torch.equal(output, local)
    assert logs["fusion_gamma"].item() == 0.0

