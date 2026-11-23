import numpy as np

from scripts.dense_shape_owner import conflicts, decide


def test_single_and_two_components_have_different_decisions():
    c = 50
    hz = np.array([80.25, 80.90])
    h = np.zeros((2, 17))
    h[:, 8] = 1
    p = np.array([.95, .99])
    a, b = np.zeros(256), np.zeros(256)
    a[c:c+2] = [.75, .25]
    b[c:c+2] = [.10, .90]
    assert decide(np.sqrt(a), c, hz, h, p) == 1
    assert decide(np.sqrt(b), c, hz, h, p) == 0
    assert decide(np.sqrt(a + .6*b), c, hz, h, p) == -1
    assert decide(np.ones_like(a), c, hz, h, p) == -1


def test_gate_radius_and_overlapping_pairs_are_frozen():
    hz = np.array([[30.5,31.25,31.99,33.,34.5,35.25,36.]])
    p = np.array([[.91,.92,.93,.99,.95,.96,.90]])
    pairs, protected = conflicts(hz, p)
    assert protected == 2 and pairs.tolist() == [[0,4]]
