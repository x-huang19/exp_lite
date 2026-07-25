from pathlib import Path

from omegaconf import OmegaConf


def test_v3_config_is_single_source_for_scene_and_render_ranges():
    path = Path(__file__).parents[1] / "config/data/simulation/line_sim_v3.yaml"
    simulation = OmegaConf.load(path).simulation
    assert list(simulation.scene.variation_ranges_hz.nonconstant) == [2.0, 5.0]
    assert simulation.scene.prevent_crossing is True
    assert simulation.scene.min_track_gap_hz == 1.0
    assert simulation.render.visibility.mode == "markov"
    assert simulation.render.on_probability == 0.80
