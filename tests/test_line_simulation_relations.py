from src.data.preprocess.spec_augment import generate_base_spec


def test_relation_scene_can_generate_crossing_tracks():
    base = generate_base_spec(
        num_lines_type="L", n_freq=64, n_frames=16,
        line_relation={"crossing": 1.0},
    )
    assert base["sampled_relation"] == "crossing"
    assert len(base["line_seqs"]) >= 2

