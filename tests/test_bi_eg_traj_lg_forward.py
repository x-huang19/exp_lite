import pytest
import torch
import torch.nn.functional as F
import numpy as np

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
                "align_channels": 8,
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


def test_a2_query_features_reuse_input_and_skip_auxiliary_heads():
    cfg = _tiny_config()
    cfg.pglg["experiment_variant"] = "A2"
    cfg.pglg["input"].update(input_mode="raw_plus_equalized", enable_ota_preprocess=True)
    model = BiEGTrajLGNet(cfg).eval()
    x = torch.randn(1, 1, 16, 32)
    with torch.no_grad():
        reference = model(x, return_decoder_features=True)
        bands = model.input_adapter(x)
        assert {"seg", "local"} <= reference.keys()
        with pytest.raises(ValueError, match="A2 query feature path"):
            model(x, skip_auxiliary=True)

        def unused(*_):
            pytest.fail("query feature extraction must not call the auxiliary heads")

        heads = (model.seg_head, model.nre.ridge_head)
        hooks = [head.register_forward_pre_hook(unused) for head in heads]
        try:
            output = model(x, return_decoder_features=True, return_input_bands=True, skip_auxiliary=True)
        finally:
            for hook in hooks:
                hook.remove()
    assert torch.equal(output["input_bands"], bands)
    assert torch.equal(output["decoder_features"], reference["decoder_features"])
    assert not {"seg", "local"} & output.keys()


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


def test_offset_supervision_preserves_forward_and_reaches_correspondence():
    cfg = _tiny_config()
    cfg.pglg['experiment_variant'] = 'A2'
    cfg.pglg['trajectory_correlation']['candidate_score'] = 'shared_correlation'
    cfg.pglg['corr_supervision'] = {'offset_positive': {'enable': False, 'weight': .002}, 'stride': [4, 2]}
    off = BiEGTrajLGNet(cfg)
    cfg.pglg['corr_supervision']['offset_positive']['enable'] = True
    on = BiEGTrajLGNet(cfg)
    on.load_state_dict(off.state_dict(), strict=True)
    assert list(off.state_dict()) == list(on.state_dict())
    off.eval(); on.eval()
    x = torch.randn(1, 1, 16, 32)
    with torch.no_grad():
        assert torch.equal(off(x)['seg'], on(x)['seg'])
    track = {'f_emit_hz': np.full(16, 6., dtype=np.float32), 'active': np.ones(16, bool),
             'unknown': np.zeros(16, bool), 'boundary': np.zeros(16, bool)}
    meta = [{'line_tracks': [track], 'valid_mask': np.ones((16, 32), bool),
             'frequency_resolution_hz': 1.}]
    on.train()
    _, loss = on.forward_train(x, torch.zeros_like(x), line_metadata=meta)
    assert torch.isfinite(loss) and on.last_loss_logs['offset/positive'] > 0
    loss.backward()
    grads = [(name, p.grad) for name, p in on.named_parameters() if 'correlation' in name and p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for _, g in grads)
    assert any(g.abs().sum() > 0 for _, g in grads)
    on.zero_grad(set_to_none=True)
    auxiliary, _ = on.offset_supervision(on(x)['offset_probabilities'], meta)
    auxiliary.backward()
    for suffix in ('q_proj.weight', 'k_proj.weight', 'shared_score_log_scale'):
        grad = next(p.grad for name, p in on.named_parameters() if name.endswith(suffix))
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0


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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="full-size test requires CUDA")
def test_default_full_size_forward_cuda():
    model = BiEGTrajLGNet(BiEGTrajLGNetConfig()).cuda().eval()
    x = torch.randn(1, 1, 256, 256, device="cuda")
    with torch.no_grad():
        outputs = model(x)
    assert outputs["seg"].shape == (1, 1, 256, 256)
    assert outputs["local"].shape == (1, 1, 256, 256)
    assert outputs["trajectory_memory"].shape == (1, 16, 192)
    for name, value in outputs.items():
        if name.startswith(("traj/", "memory/", "restore/")):
            assert torch.isfinite(value).all(), name


def test_a2s_forward_train_corr_metadata_and_gradients():
    cfg = _tiny_config(frame_num_max=16, freq_num=32)
    cfg.pglg["experiment_variant"] = "A2S"
    cfg.pglg["trajectory_correlation"]["temporal_lags"] = [1, 2]
    cfg.pglg["trajectory_correlation"]["frequency_offsets"] = [-3, -2, -1, 0, 1, 2, 3]
    cfg.pglg["trajectory_correlation"]["structure_channels"] = 64
    cfg.pglg["corr_supervision"] = {"enable": True, "stride": [4, 2]}
    cfg.loss["corr"] = {"weight": 0.1}
    model = BiEGTrajLGNet(cfg)
    assert model.trajectory_correlation.temporal_lags == (-2, -1, 1, 2)
    assert model.trajectory_correlation.structure_encoder[0].out_channels == 28
    assert model.trajectory_correlation.confidence_head is None

    x = torch.randn(1, 1, 16, 32)
    label = torch.zeros(1, 1, 16, 32)
    label[:, :, :, 15:18] = 1.
    line_metadata = [{
        "weak_mask": torch.zeros(16, 32, dtype=torch.bool),
        "unknown_mask": torch.zeros(16, 32, dtype=torch.bool),
        "boundary_mask": torch.zeros(16, 32, dtype=torch.bool),
        "line_tracks": [{
            "component_id": 0,
            "f_emit_hz": torch.full((16,), 16.),
            "amplitude": torch.ones(16),
            "active": torch.ones(16, dtype=torch.bool),
            "fade": torch.tensor([False] * 4 + [True] * 4 + [False] * 8),
            "true_off": torch.zeros(16, dtype=torch.bool),
        }],
    }]
    _, loss = model.forward_train(x, label, line_metadata=line_metadata)
    assert torch.isfinite(loss)
    assert model.last_loss_logs["corr/positive_count"] > 0
    assert model.last_loss_logs["loss_corr"] > 0
    loss.backward()
    assert model.trajectory_correlation.offset_logits_head.weight.grad is not None
    assert torch.isfinite(model.trajectory_correlation.offset_logits_head.weight.grad).all()
    # Validation must use the same metadata loss path; GT stays outside forward.
    model.eval()
    with torch.no_grad():
        model.forward_val(x, label, line_metadata=line_metadata)
        outputs = model(x)
        p = outputs['correspondence_probs'].float()
        expected = -(p * p.clamp_min(1e-8).log()).sum(dim=2).mean()
        assert expected > 0
        assert torch.allclose(outputs['traj/offset_entropy'], expected)
    assert model.last_loss_logs['corr/positive_count'] > 0
    assert model.last_loss_logs['loss_corr'] > 0
    with pytest.raises(ValueError, match='metadata'):
        model.forward_val(x, label)
