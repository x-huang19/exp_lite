"""Fixed latent-scene, online-rendered line dataset."""

from src.data.module.simulate_line_dataset import DatasetOnlineGenerate


class FixedSceneOnlineRenderDataset(DatasetOnlineGenerate):
    """Compatibility wrapper exposing the explicit fixed-scene branch name."""

    def __init__(self, cfg, pipeline, dataset_role="train"):
        cfg.data_mode = "fixed_scene_online_render"
        super().__init__(cfg, pipeline, dataset_role=dataset_role)
