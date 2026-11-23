import numpy as np

from scripts.single_band_mdl_baseline import image, response_candidates, targets


def test_axes_and_band_edges():
    points = [(0, 0), (255, 255), (37, 192)]
    for frame, frequency_bin in points:
        probability = np.ones((1, 1), dtype=np.float32)
        candidate, boxes = response_candidates([{'bounds': (frame, frequency_bin, frame + 1, frequency_bin + 1),
                                                  'probability': probability, 'score': .8, 'box': [0, 0, 1, 1]}])
        hz, score, pixel = candidate
        assert pixel and hz[frequency_bin, frame] == 30 + frequency_bin
        assert np.isclose(score[frequency_bin, frame], .8)
        assert len(boxes) == 1


def test_unknown_background_and_conflict_are_ignored():
    sample = {'f_hz': np.full((1, 256), 100.), 'position_valid': np.ones((1, 256), bool),
              'activity': np.ones((1, 256), bool), 'native_background_unknown': True}
    sample['position_valid'][0, 100:120] = False
    result = targets(sample, 'cpu')
    assert len(result['boxes']) == 2
    assert any(np.array_equal(b, [0, 0, 256, 256]) for b in result['ignore_boxes'].numpy())
    assert len(result['ignore_boxes']) == 2


def test_image_transposes_without_interpolating():
    source = np.ones((1, 256, 256), np.float32)
    source[0, 51, 203] = 2
    converted = image({'mixture': source})
    assert converted.shape == (256, 256)
    assert converted[203, 51] > converted[51, 203]


def test_native_grid_keeps_isolated_known_frame_without_filling_ambiguous_time():
    sample = {'f_hz': np.full((1, 256), 100.), 'position_valid': np.zeros((1, 256), bool),
              'activity': np.zeros((1, 256), bool), 'native_background_unknown': False}
    sample['activity'][0, 10:13] = True
    sample['position_valid'][0, 11] = True
    result = targets(sample, 'cpu')
    np.testing.assert_allclose(result['boxes'].numpy()[:, (0, 2)], [[11, 12]], atol=1e-4)
    np.testing.assert_allclose(result['ignore_boxes'].numpy()[:, (0, 2)], [[10, 11], [12, 13]], atol=1e-4)
    assert not len(targets(sample, 'cpu', legacy_grid=True)['boxes'])
