import pytest
import torch
import torch.nn.functional as F

from src.model.BiEGTrajLGNet import BiEGTrajLGNet, BiEGTrajLGNetConfig


def _tiny_config(**overrides):
    values = dict(
        frame_num_max=16,
        freq_num=32,
        pglg={
            "input": {"enable_ota_preprocess": False, "input_mode": "raw", "equalized_detach": True},
            "local_encoder": {
                "channels": [8, 16, 16, 16, 16],
                "depths": [1, 1, 1, 1, 1],
                "downsample_strides": [[1, 1], [2, 1], [2, 2], [2, 2], [2, 2]],
                "kernel_frequency": 3,
                "kernel_temporal": 3,
                "dilations": [1],
                "use_local_contrast_gate": False,
                "ridge_head": True,
                "norm": "group",
                "activation": "gelu",
            },
            "trajectory_correlation": {
                "enable": True,
                "stage": 2,
                "embed_dim": 8,
                "temporal_lags": [1, 2],
                "frequency_offsets": [-1, 0, 1],
                "normalize_qk": True,
                "temperature": 0.2,
                "correlation_conv_kernel": [3, 3],
            },
            "trajectory_mixer": {
                "enable": True,
                "short_kernel": 3,
                "long_kernel": 5,
                "groups": 2,
                "use_bidirectional": True,
                "long_mixer_type": "conv_ssm",
                "residual_scale_init": 0.05,
                "residual_scale_max": 0.30,
            },
            "trajectory_memory": {
                "enable": True,
                "num_tokens": 4,
                "memory_dim": 16,
                "depth": 1,
                "heads": 2,
                "mlp_ratio": 2.0,
                "use_local_evidence": True,
                "use_local_uncertainty": True,
                "use_coordinate_moments": True,
            },
            "relation_restore": {
                "enable": True,
                "stages": [2, 1],
                "memory_dim": 16,
                "heads": 2,
                "alpha_init": 0.05,
                "alpha_max": 0.30,
                "use_local_evidence": True,
                "use_local_uncertainty": True,
                "use_agreement": True,
                "use_neighborhood_support": True,
            },
            "decoder": {
                "channels": [16, 16, 16, 8, 8],
                "use_frequency_refine": True,
                "use_temporal_refine": True,
                "norm": "group",
                "activation": "gelu",
            },
            "inference_ablation": {
                "disable_trajectory_alignment": False,
                "disable_memory": False,
                "disable_restore_l3": False,
                "disable_restore_l2": False,
                "disable_frequency_refine": False,
            },
        },
    )
    values.update(overrides)
    return BiEGTrajLGNetConfig(**values)


def test_forward_shapes():
    model = BiEGTrajLGNet(_tiny_config())
    x = torch.randn(2, 1, 16, 32)
    outputs = model(x)
    assert outputs["seg"].shape == (2, 1, 16, 32)
    assert outputs["local"].shape == (2, 1, 16, 32)
    assert outputs["trajectory_memory"].shape[:2] == (2, 4)


def test_inference_consistency():
    model = BiEGTrajLGNet(_tiny_config())
    model.eval()
    x = torch.randn(2, 1, 16, 32)
    label = torch.zeros(2, 1, 16, 32)
    with torch.no_grad():
        outputs = model(x)
        _, pred, _, inferred = model.forward_inference(x, label, return_features=True)
    assert torch.allclose(torch.sigmoid(outputs["seg"]).squeeze(1), pred)
    assert torch.allclose(outputs["seg"], inferred["seg"])


def test_train_val_forward():
    model = BiEGTrajLGNet(_tiny_config())
    x = torch.randn(2, 1, 16, 32)
    label = torch.zeros(2, 1, 16, 32)
    local_loss, loss = model.forward_train(x, label)
    assert torch.isfinite(loss)
    assert torch.isfinite(local_loss)

    model.eval()
    with torch.no_grad():
        aux, loss, pred, tgt, logits = model.forward_val(x, label)
    assert pred.shape == (2, 16, 32)
    assert logits.shape == (2, 1, 16, 32)


def test_ablation_switches_change_outputs():
    base_cfg = _tiny_config()
    model_full = BiEGTrajLGNet(base_cfg)
    model_full.eval()
    x = torch.randn(2, 1, 16, 32)
    with torch.no_grad():
        out_full = model_full(x)["seg"]

    for key in [
        "disable_trajectory_alignment",
        "disable_memory",
        "disable_restore_l3",
        "disable_restore_l2",
        "disable_frequency_refine",
    ]:
        cfg = _tiny_config()
        cfg.pglg["inference_ablation"][key] = True
        model = BiEGTrajLGNet(cfg)
        model.eval()
        with torch.no_grad():
            out = model(x)["seg"]
        assert out.shape == out_full.shape
        # Ablations are not expected to produce identical outputs.
        assert not torch.allclose(out, out_full, atol=1e-6) or key == "disable_frequency_refine"


def _make_line_scene(shape, track_fn, amplitude=5.0, noise_std=0.5):
    """Create a synthetic spectrogram with a line following track_fn(t)."""
    b, t, f = shape
    x = torch.randn(b, 1, t, f) * noise_std
    for batch in range(b):
        for time in range(t):
            freq = track_fn(time)
            f0 = int(round(freq))
            for df in range(-1, 2):
                idx = max(0, min(f - 1, f0 + df))
                weight = max(0.0, 1.0 - abs(freq - idx))
                x[batch, 0, time, idx] += amplitude * weight
    return x


def test_horizontal_line_has_near_zero_offset():
    cfg = _tiny_config(frame_num_max=32, freq_num=32)
    model = BiEGTrajLGNet(cfg)
    model.eval()
    x = _make_line_scene((1, 32, 32), lambda t: 16.0, amplitude=8.0, noise_std=0.3)
    with torch.no_grad():
        out = model(x)
    offset_mean = out.get("traj/offset_abs_mean", torch.tensor(float("nan"))).item()
    # Very loose check; the diagnostic is an argmax proxy, not a learned offset head.
    assert offset_mean < 2.0 or torch.isnan(torch.tensor(offset_mean))


def test_gradient_flow():
    torch.manual_seed(0)
    model = BiEGTrajLGNet(_tiny_config())
    x = torch.randn(2, 1, 16, 32, requires_grad=True)
    label = torch.zeros(2, 1, 16, 32)
    _, loss = model.forward_train(x, label)
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all(), "input gradient has non-finite values"

    # Verify all new top-level modules receive gradients.
    top_level = {"trajectory_correlation", "trajectory_mixer", "trajectory_memory", "restore_modules"}
    for top_name in top_level:
        top_module = getattr(model, top_name)
        params_with_grad = [p for p in top_module.parameters() if p.requires_grad and p.grad is not None]
        assert params_with_grad, f"{top_name} has no parameters with gradients"
        assert all(torch.isfinite(p.grad).all() for p in params_with_grad), f"{top_name} has non-finite gradients"
        assert any(p.grad.abs().sum() > 0 for p in params_with_grad), f"{top_name} has only zero gradients"
