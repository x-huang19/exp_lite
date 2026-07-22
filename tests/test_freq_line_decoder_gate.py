import torch

from src.module.FreqLineNetV3 import DecoderFusionBlock, LocalGlobalDecoder


def test_gated_difference_is_identity_initialized_near_point_nine():
    block = DecoderFusionBlock(
        4, 4, 4, True, "group", "gelu", difference_mode="gated",
        difference_gate_identity_init=True,
    )
    decoder = torch.randn(1, 4, 4, 4)
    local = torch.randn(1, 4, 8, 8)
    global_ = torch.randn_like(local)
    output = block(decoder, local, global_)
    assert output.shape == local.shape
    assert 0.88 < block.last_stats["difference_gate_mean"].item() < 0.92


def test_global_supported_local_gate_is_bounded():
    decoder = LocalGlobalDecoder(
        (4, 8, 16, 32), (16, 8, 4, 4), True, "group", "gelu",
        difference_mode="gated", use_global_supported_local_gate=True,
        local_gate_beta=0.25,
    )
    local_skips = [torch.randn(1, c, 16 // (2 ** i), 16 // (2 ** i)) for i, c in enumerate((4, 8, 16, 32))]
    global_skips = [torch.randn_like(item) for item in local_skips]
    output, _ = decoder(local_skips, global_skips)
    assert output.shape[-2:] == local_skips[0].shape[-2:]
    assert 0.75 <= decoder.last_stats["local_gate_min"].item() <= 1.25
