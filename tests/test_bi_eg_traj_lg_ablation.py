import copy

import pytest
import torch

from src.model.BiEGTrajLGNet import BiEGTrajLGNet
from tests.test_bi_eg_traj_lg_forward import _tiny_config


def _ablation_model(state, key):
    cfg = _tiny_config()
    cfg.pglg["inference_ablation"][key] = True
    model = BiEGTrajLGNet(cfg).eval()
    model.load_state_dict(state, strict=True)
    return model


@pytest.fixture
def full_state():
    torch.manual_seed(7)
    return copy.deepcopy(BiEGTrajLGNet(_tiny_config()).eval().state_dict())


def test_disable_trajectory_alignment_strict_load_and_bypass(full_state):
    model = _ablation_model(full_state, "disable_trajectory_alignment")
    calls = []
    handle = model.trajectory_correlation.register_forward_hook(
        lambda *args: calls.append(True)
    )
    with torch.no_grad():
        outputs = model(torch.randn(1, 1, 16, 32))
    handle.remove()
    assert outputs["seg"].shape == (1, 1, 16, 32)
    assert calls == []


def test_disable_memory_strict_load_and_bypasses_memory_and_restore(full_state):
    model = _ablation_model(full_state, "disable_memory")
    memory_calls = []
    restore_calls = []
    handles = [
        model.trajectory_memory.register_forward_hook(
            lambda *args: memory_calls.append(True)
        )
    ]
    handles.extend(
        module.register_forward_hook(lambda *args: restore_calls.append(True))
        for module in model.restore_modules.values()
    )
    with torch.no_grad():
        outputs = model(torch.randn(1, 1, 16, 32))
    for handle in handles:
        handle.remove()
    assert outputs["seg"].shape == (1, 1, 16, 32)
    assert outputs["trajectory_memory"] is None
    assert memory_calls == []
    assert restore_calls == []


@pytest.mark.parametrize(
    "key,disabled_stage,enabled_stage",
    [
        ("disable_restore_l3", "2", "1"),
        ("disable_restore_l2", "1", "2"),
    ],
)
def test_restore_ablation_mapping_strict_load(
    full_state, key, disabled_stage, enabled_stage
):
    model = _ablation_model(full_state, key)
    calls = {stage: [] for stage in model.restore_modules}
    handles = [
        module.register_forward_hook(
            lambda *args, stage=stage: calls[stage].append(True)
        )
        for stage, module in model.restore_modules.items()
    ]
    with torch.no_grad():
        outputs = model(torch.randn(1, 1, 16, 32))
    for handle in handles:
        handle.remove()
    assert outputs["seg"].shape == (1, 1, 16, 32)
    assert calls[disabled_stage] == []
    assert calls[enabled_stage] == [True]


def test_disable_frequency_refine_strict_load_and_zeroes_frequency_path(full_state):
    model = _ablation_model(full_state, "disable_frequency_refine")
    frequency_inputs = []

    def capture_frequency_input(module, args):
        refine_input = args[0]
        frequency_inputs.append(refine_input[:, : refine_input.shape[1] // 2])

    handles = [
        block.refine_proj.register_forward_pre_hook(capture_frequency_input)
        for block in [model.decoder.deep, *model.decoder.blocks]
    ]
    with torch.no_grad():
        outputs = model(torch.randn(1, 1, 16, 32))
    for handle in handles:
        handle.remove()
    assert outputs["seg"].shape == (1, 1, 16, 32)
    assert frequency_inputs
    assert all(torch.count_nonzero(value) == 0 for value in frequency_inputs)
