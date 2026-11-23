import numpy as np

from scripts.single_band_paper_evaluate import predict, single_fragments


def test_single_tone_split_requires_unique_two_frame_support():
    sample = {"f_hz": np.full((1, 6), 85.),
              "position_valid": np.ones((1, 6), dtype=bool),
              "activity": np.ones((1, 6), dtype=bool)}
    tracks = np.array([[85., 85., np.nan, np.nan, np.nan, np.nan],
                       [85.2, 85.2, np.nan, np.nan, np.nan, np.nan],
                       [np.nan, np.nan, 85., 85., np.nan, np.nan],
                       [np.nan, np.nan, np.nan, np.nan, 85., np.nan]])
    assert single_fragments(tracks, sample) == 1
    sample["activity"][0, 3] = False
    assert single_fragments(tracks, sample) == 0


def test_baseline_predict_does_not_receive_truth_or_event_fields():
    class Adapter:
        @staticmethod
        def predict(model, presented):
            assert [list(sample) for sample in presented] == [["mixture"]]
            return [(np.empty((0, 256)), np.empty((0, 256)), True)]

    samples = [{"mixture": np.zeros((1, 256, 256)), "f_hz": None, "event": None}]
    assert len(predict(Adapter, None, samples)) == 1
