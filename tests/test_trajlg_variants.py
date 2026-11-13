"""Construction-time variant tests for BiEGTrajLGNet (semantics-fixes S1-S4).

Covers: rung manifests/adjacency, direct L3 readout sensitivity, alignment
gradient flow, memory/restore readouts, boundary-safe all-invalid correlation,
full-parameter participation, and cross-rung checkpoint loading.
"""

import copy

import pytest
import torch
import torch.nn.functional as F

from src.model.BiEGTrajLGNet import (
    _TRAJLG_VARIANT_PLANS,
    _TRAJLG_VARIANT_PREDECESSOR,
    BiEGTrajLGNet,
    BiEGTrajLGNetConfig,
)
from tests.test_bi_eg_traj_lg_forward import _tiny_config

RUNGS = ["A1", "A2", "A3", "A4", "A5a", "A5b"]


def _variant_config(variant, **pglg_overrides):
    cfg = _tiny_config()
    pglg = copy.deepcopy(dict(cfg.pglg))
    pglg["experiment_variant"] = variant
    pglg.update(pglg_overrides)
    cfg.pglg = pglg
    return cfg


def _build(variant, **pglg_overrides):
    return BiEGTrajLGNet(_variant_config(variant, **pglg_overrides))


def _param_names(model):
    return {name for name, p in model.named_parameters() if p.requires_grad}


def _forward_loss(model, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(2, 1, 16, 32)
    label = (torch.rand(2, 1, 16, 32) > 0.8).float()
    outputs = model(x)
    loss = model._loss(outputs, label, None)
    return outputs, loss


# ---------------------------------------------------------------- manifests


@pytest.mark.parametrize("rung", RUNGS)
def test_manifest_identity_and_predecessor(rung):
    model = _build(rung)
    manifest = model.variant_manifest()
    assert manifest["variant"] == rung
    assert manifest["predecessor"] == _TRAJLG_VARIANT_PREDECESSOR[rung]
    plan = _TRAJLG_VARIANT_PLANS[rung]
    assert manifest["modules"]["correlation"] is plan["correlation"]
    assert manifest["modules"]["memory"] is plan["memory"]
    assert manifest["modules"]["restore_stages"] == list(plan["restore_stages"])
    expected_decoder = "ThinLineDecoder" if plan["thin_decoder"] else "PlainUNetDecoder"
    expected_head = "ThinLineHead" if plan["thin_head"] else "Conv2d1x1"
    assert manifest["decoder"] == expected_decoder
    assert manifest["head"] == expected_head


def test_full_default_matches_legacy_graph():
    """Absent/`full` variant keeps every module and the thin scaffold."""
    for cfg in (_tiny_config(), _variant_config("full")):
        model = BiEGTrajLGNet(cfg)
        manifest = model.variant_manifest()
        assert manifest["variant"] == "full"
        assert manifest["predecessor"] is None
        assert all(manifest["modules"][k] for k in ("correlation", "mixer", "memory"))
        assert manifest["modules"]["restore_stages"] == [2, 1]
        assert manifest["decoder"] == "ThinLineDecoder" and manifest["head"] == "ThinLineHead"


def test_b0_rejected_and_unknown_rejected():
    with pytest.raises(ValueError):
        _build("B0")
    with pytest.raises(ValueError):
        _build("A9")


def test_adjacent_rungs_param_supersets():
    params = {rung: _param_names(_build(rung)) for rung in RUNGS}
    # A1 -> A2 adds the correlation volume plus the mixer alignment heads
    # (the mixer omits align/value/lag projections on non-alignment rungs).
    delta = params["A2"] - params["A1"]
    assert delta and all(
        name.startswith(
            (
                "trajectory_correlation.",
                "trajectory_mixer.align_proj.",
                "trajectory_mixer.lag_weight_proj.",
                "trajectory_mixer.value_proj.",
                "trajectory_mixer.value_out.",
            )
        )
        for name in delta
    ), sorted(delta)[:5]
    # A1 keeps a lean mixer: no alignment heads of its own.
    assert not any(name.startswith("trajectory_mixer.align_proj.") for name in params["A1"])
    # A2 -> A3 adds memory + restore stage 2 only.
    delta = params["A3"] - params["A2"]
    assert delta and all(
        name.startswith(("trajectory_memory.", "restore_modules.2.")) for name in delta
    )
    # A3 -> A4 adds restore stage 1 only.
    delta = params["A4"] - params["A3"]
    assert delta and all(name.startswith("restore_modules.1.") for name in delta)


def test_inactive_rungs_have_no_trainable_shells():
    from src.module.blocks.plain_unet_decoder import PlainUNetDecoder
    from src.module.blocks.thin_line_decoder import ThinLineDecoder

    a1 = _build("A1")
    param_names = _param_names(a1)
    assert not any(name.startswith("trajectory_correlation.q_proj") for name in param_names)
    assert not any(name.startswith("trajectory_memory.") for name in param_names)
    assert not any(name.startswith("restore_modules.") for name in param_names)
    assert isinstance(a1.decoder, PlainUNetDecoder) and not isinstance(a1.decoder, ThinLineDecoder)
    assert not a1.thin_head_active


def test_a0_sends_unmixed_l3_to_plain_decoder():
    model = _build("A0").eval()
    assert not model.trajectory_correlation.enable and not model.trajectory_mixer.enable
    assert not model.trajectory_memory.enable and not model.restore_stages
    assert model.variant_manifest()["decoder"] == "PlainUNetDecoder"
    features, skips = [], []
    encoder = model.nre.register_forward_hook(lambda module, args, out: features.append(out[0][2]))
    decoder = model.decoder.register_forward_pre_hook(lambda module, args: skips.append(args[1][1]))
    try:
        with torch.no_grad():
            model(torch.randn(1, 1, 16, 32))
    finally:
        encoder.remove()
        decoder.remove()
    assert len(features) == len(skips) == 1
    assert torch.equal(features[0], skips[0])


# ------------------------------------------------------- causal readout flow


def test_a1_direct_l3_readout_is_sensitive():
    """Perturbing mixer weights must change A1 output (direct decoder route)."""
    torch.manual_seed(0)
    model = _build("A1").eval()
    x = torch.randn(1, 1, 16, 32)
    with torch.no_grad():
        base = model(x)["seg"]
        with torch.no_grad():
            weight = model.trajectory_mixer.short_temporal[0].weight
            weight.add_(0.05 * torch.randn_like(weight))
        perturbed = model(x)["seg"]
    assert not torch.allclose(base, perturbed)


def test_a2_alignment_gradient_flow():
    model = _build("A2")
    _, loss = _forward_loss(model, seed=1)
    loss.backward()
    q_grad = model.trajectory_correlation.q_proj.weight.grad
    assert q_grad is not None and torch.isfinite(q_grad).all() and q_grad.abs().sum() > 0


def test_a3_memory_readout_gradient_flow():
    model = _build("A3")
    _, loss = _forward_loss(model, seed=2)
    loss.backward()
    memory_grads = {
        name: p.grad.abs().sum().item()
        for name, p in model.named_parameters()
        if name.startswith("trajectory_memory.") and p.grad is not None
    }
    assert any(v > 0 for v in memory_grads.values()), f"no gradient reached memory: {memory_grads}"
    restore_grads = {
        name: p.grad.abs().sum().item()
        for name, p in model.named_parameters()
        if name.startswith("restore_modules.2.") and p.grad is not None
    }
    assert any(v > 0 for v in restore_grads.values()), "no gradient reached restore stage 2"


def test_every_trainable_parameter_participates_per_rung():
    """Full participation audit: every trainable param receives a gradient."""
    for rung in RUNGS:
        model = _build(rung)
        _, loss = _forward_loss(model, seed=3)
        loss.backward()
        missing = [
            name
            for name, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
        ]
        assert not missing, f"{rung}: params without finite grads: {missing[:5]}"


# --------------------------------------------------------- boundary safety


def test_all_invalid_alignment_is_neutral_and_gradient_free():
    """With every candidate invalid, aligned context must be exactly zero:
    outputs are independent of the alignment logits and their gradients vanish."""
    model = _build("A2")
    mixer = model.trajectory_mixer
    feature = torch.randn(2, mixer.channels, 8, 12)
    b, _, t, f_dim = feature.shape
    n_lag, n_offset = len(mixer.temporal_lags), len(mixer.frequency_offsets)
    valid_mask = torch.zeros(b, n_lag, n_offset, t, f_dim, dtype=torch.bool)

    logits_a = torch.randn(b, n_lag, n_offset, t, f_dim)
    logits_b = torch.randn(b, n_lag, n_offset, t, f_dim)
    out_a = mixer(feature, alignment_logits=logits_a.requires_grad_(True), valid_mask=valid_mask)["output"]
    out_b = mixer(feature, alignment_logits=logits_b.requires_grad_(True), valid_mask=valid_mask)["output"]
    assert torch.allclose(out_a, out_b, atol=1e-6)
    assert torch.isfinite(out_a).all()

    out_a.sum().backward()
    assert logits_a.grad is not None and logits_a.grad.abs().sum() == 0


def test_correlation_neutral_fill_reaches_structure_encoder():
    """Invalid cells must be neutral before encoding: diagnostics expose the
    validity mass and the offset path stays finite on boundary-heavy inputs."""
    model = _build("A2", trajectory_correlation={"temporal_lags": [6], "frequency_offsets": [2], "stage": 2})
    model.eval()
    x = torch.randn(1, 1, 16, 32)
    with torch.no_grad():
        outputs = model(x)
    assert torch.isfinite(outputs["seg"]).all()
    diag_keys = set(outputs.keys())
    assert "traj/valid_candidate_mean" in diag_keys
    assert "traj/all_invalid_location_ratio" in diag_keys
    # lag 6 / offset 2 on a [16,32] grid leaves a fully-invalid band at high f.
    assert outputs["traj/all_invalid_location_ratio"].item() > 0.0


def test_boundary_gradients_finite_end_to_end():
    model = _build("A2", trajectory_correlation={"temporal_lags": [6], "frequency_offsets": [2]})
    _, loss = _forward_loss(model, seed=4)
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"non-finite grad in {name}"


# ------------------------------------------------------------ checkpoint io


def test_strict_load_compatibility_across_rungs():
    """Adjacent-rung checkpoints load leniently; same-rung loads strictly."""
    donor = _build("A4")
    recipient = _build("A5a")
    result = recipient.load_state_dict(donor.state_dict(), strict=False)
    assert result.missing_keys and all(k.startswith(("decoder.", "seg_head.")) for k in result.missing_keys)
    assert result.unexpected_keys and all(k.startswith("decoder.") for k in result.unexpected_keys)

    twin_a, twin_b = _build("A2"), _build("A2")
    twin_b.load_state_dict(twin_a.state_dict(), strict=True)
