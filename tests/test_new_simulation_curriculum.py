from src.callbacks.new_simulation_curriculum import NewSimulationCurriculumCallback
from src.train import _uses_new_bi_eg_curriculum


def test_offline_mixed_subset_preserves_requested_h0_ratio():
    items = [[f"h0-{i}", "label", True] for i in range(20)]
    items += [[f"h1-{i}", "label", False] for i in range(80)]
    selected = NewSimulationCurriculumCallback._stratified_subset(items, 40, 0.10, 123)
    assert len(selected) == 40
    assert sum(item[2] is True for item in selected) == 4


def test_trajectory_model_uses_continuous_new_data_curriculum():
    cfg = {
        "new_data_root": "/tmp/new-data",
        "model": {
            "_target_": "src.model.BiEGTrajLGNet.BiEGTrajLGNetConfig",
        },
    }
    assert _uses_new_bi_eg_curriculum(cfg)
    cfg["model"]["_target_"] = "src.model.BiEGPGLGNetLite.BiEGPGLGNetLiteConfig"
    assert not _uses_new_bi_eg_curriculum(cfg)
