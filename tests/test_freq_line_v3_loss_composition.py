import torch

from src.model.FreqLineNetV3 import FreqLineNetV3Model, FreqLineNetV3ModelConfig


def _model(exclude_h0=True):
    return FreqLineNetV3Model(FreqLineNetV3ModelConfig(
        channels=(4, 4, 4, 4), depths=(1, 1, 1, 1),
        downsample_strides=((1, 1), (2, 1), (2, 2), (2, 2)),
        local={"norm": "group", "activation": "gelu", "dilations": (1,)},
        global_config={"num_heads": (1, 1, 1, 1), "depths": (1, 1, 1, 1), "sequence_chunk_size": 8},
        interaction={"gate_mode": "bounded_tanh", "use_layerscale": True},
        decoder={"channels": (4, 4, 4, 4)}, frame_num_max=8, freq_num=8,
        use_focal_loss=True, loss={
            "primary_type": "asymmetric_focal",
            "hard_negative": {"enable": True, "exclude_h0": exclude_h0, "min_k": 1, "max_k": 8},
            "h0": {"enable": True, "min_k": 1, "max_k": 8},
        },
    ))


def test_explicit_h0_is_excluded_from_regular_hard_negative():
    logits = torch.zeros(2, 1, 2, 4)
    target = torch.zeros_like(logits)
    target[0, :, 0, 0] = 1.0
    logits[0] = -2.0
    logits[0, :, 0, 0] = 8.0
    logits[1] = 8.0
    model = _model(True)
    model._segmentation_loss(logits, target, torch.tensor([False, True]))
    excluded_max = model.last_loss_logs["hard_negative_prob_max"].item()
    model = _model(False)
    model._segmentation_loss(logits, target, torch.tensor([False, True]))
    included_max = model.last_loss_logs["hard_negative_prob_max"].item()
    assert excluded_max < 0.2
    assert included_max > 0.99


def test_local_structure_setter_updates_effective_and_legacy_weights():
    model = _model()
    model.set_local_structure_weight(0.03)
    assert model.local_structure_weight == 0.03
    assert model.ls_loss_weight == 0.03
    try:
        model.set_local_structure_weight(-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("negative local structure weights must be rejected")
