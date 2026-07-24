import torch
from types import SimpleNamespace
from omegaconf import OmegaConf

from src.callbacks.freq_line_curriculum import FreqLineCurriculumCallback
from src.callbacks.freq_line_checkpoint import FreqLineModelCheckpoint
from src.model.FreqLineNetV3 import FreqLineNetV3Model, FreqLineNetV3ModelConfig


def _root_cfg(**overrides):
    cfg = OmegaConf.create({
        "train_type": "online_ger",
        "curriculum": {
            "enabled": True,
            "snrs": [20, 22, 24, 26, 28],
            "epochs_per_snr": 10,
            "mixed_epochs": 10,
            "fixed_num_lines_type": "L",
            "mixed_num_lines_type": "L",
            "mixed_random_snr": True,
        },
    })
    OmegaConf.update(cfg, "curriculum", overrides, merge=True)
    return cfg


def test_curriculum_is_strict_fixed_snr_then_mixed_without_s_warmup():
    cfg = _root_cfg()
    plan = FreqLineCurriculumCallback._plan(cfg)
    assert [(stage["start"], stage["end"], stage["name"]) for stage in plan] == [
        (0, 10, "snr_-20"),
        (10, 20, "snr_-22"),
        (20, 30, "snr_-24"),
        (30, 40, "snr_-26"),
        (40, 50, "snr_-28"),
        (50, 60, "mixed"),
    ]
    assert all(stage["num_lines_type"] == "L" for stage in plan)
    assert all(not stage["random_snr"] for stage in plan[:-1])
    assert plan[-1]["random_snr"] is True
    assert FreqLineCurriculumCallback.stage_for_epoch(cfg, 23)["name"] == "snr_-24"
    assert FreqLineCurriculumCallback.stage_for_epoch(cfg, 59)["name"] == "mixed"


def test_bounded_gate_and_layerscale_ranges_are_stable():
    cfg = FreqLineNetV3ModelConfig(
        channels=(4, 4, 4, 4),
        depths=(1, 1, 1, 1),
        downsample_strides=((1, 1), (2, 1), (2, 2), (2, 2)),
        local={"norm": "group", "activation": "gelu", "dilations": (1,)},
        global_config={"num_heads": (1, 1, 1, 1), "depths": (1, 1, 1, 1), "sequence_chunk_size": 8},
        interaction={
            "gate_mode": "bounded_tanh",
            "gate_beta": 0.25,
            "use_layerscale": True,
            "layer_scale_mode": "bounded_tanh",
            "layer_scale_max": 0.1,
        },
        decoder={"channels": (4, 4, 4, 4)},
        frame_num_max=8,
        freq_num=8,
    )
    model = FreqLineNetV3Model(cfg)
    block = model.network.interactions[0]
    local = torch.randn(1, 4, 8, 8)
    with torch.no_grad():
        block(local, local.clone())
    stats = block.last_stats
    assert 0.75 <= stats["gate_min"].item() <= stats["gate_max"].item() <= 1.25
    assert stats["gamma_l2g"].abs().item() <= 0.1
    assert stats["gamma_g2l"].abs().item() <= 0.1
    assert abs(stats["gate_mean"].item() - 1.0) < 1e-3


def test_role_checkpoints_have_distinct_reloadable_state_keys():
    anchor = FreqLineModelCheckpoint(monitor="val_line_f1", mode="max", freq_line_role="anchor")
    legacy = FreqLineModelCheckpoint(monitor="val_line_f1", mode="max", freq_line_role="legacy")
    assert anchor.state_key != legacy.state_key


def test_mixed_override_updates_every_optimizer_param_group():
    cfg = _root_cfg(mixed_lr=1.0e-5, mixed_lr_mode="override")
    callback = FreqLineCurriculumCallback()
    optimizer = torch.optim.Adam([torch.nn.Parameter(torch.ones(())), torch.nn.Parameter(torch.ones(()))], lr=3.0e-5)
    optimizer.add_param_group({"params": [torch.nn.Parameter(torch.ones(()))], "lr": 2.0e-5})
    trainer = SimpleNamespace(optimizers=[optimizer], lr_scheduler_configs=[], lightning_module=None, is_global_zero=False)
    callback._apply_mixed_controls(trainer, cfg)
    assert all(abs(group["lr"] - 1.0e-5) < 1.0e-12 for group in optimizer.param_groups)
