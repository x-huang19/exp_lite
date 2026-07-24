from src.data.preprocess.spec_augment import generate_base_spec
from src.data.preprocess.line_scene import generate_stateful_track


def test_first_version_forces_non_crossing_tracks():
    base = generate_base_spec(
        num_lines_type="L", n_freq=64, n_frames=16,
        line_relation={"crossing": 1.0},
    )
    assert base["sampled_relation"] == "separated"
    assert len(base["line_seqs"]) >= 2
    tracks = [track for track, _ in base["line_seqs"]]
    for first, second in zip(tracks, tracks[1:]):
        assert (second - first).min() >= base["min_track_gap"] - 1e-6


def test_linear_track_total_variation_is_limited_to_two_to_five_hz():
    track = generate_stateful_track(
        n_frames=256,
        start_frequency=80.0,
        frequency_bounds=(2.0, 254.0),
        track_type="linear",
        variation_range=(2.0, 5.0),
    )
    assert 2.0 - 1e-6 <= abs(float(track[-1] - track[0])) <= 5.0 + 1e-6
