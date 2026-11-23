import numpy as np

from scripts.dense_temporal_owner import protect


def test_resolved_centers_must_continue_separately_on_both_sides():
    hz = np.array([[31.,32.], [31.45,31.55], [31.,32.]])
    score = np.full_like(hz, .95)
    single = score.copy()
    single[1,0] = 0
    pairs = np.array([[1,0]])
    kept, before, after, restored = protect(hz, score, single, pairs)
    assert before[0] and after[0] and restored[0]
    np.testing.assert_array_equal(kept, score)
    for next_hz, next_scores in (([31.25,32.], [.95,.95]), ([31.,32.], [.9,.95]),
                                 ([31.45,31.55], [.95,.95])):
        hz[2], score[2] = next_hz, next_scores
        kept, before, after, restored = protect(hz, score, single, pairs)
        assert before[0] and not after[0] and not restored[0]
        assert kept[1,0] == 0


def test_end_frames_cannot_borrow_support_from_other_end():
    hz = np.array([[31.,32.], [31.,32.]])
    p = np.ones_like(hz)
    single = p.copy()
    single[:,1] = 0
    kept, _, _, restored = protect(hz, p, single, np.array([[0,0],[1,0]]))
    assert not restored.any()
    np.testing.assert_array_equal(kept, single)
