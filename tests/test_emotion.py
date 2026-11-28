from face_emotion.emotion import aggregate, dominant, softmax

def test_softmax_sums_to_one():
    import numpy as np
    np.testing.assert_allclose(softmax([1.0, 2.0, 3.0]).sum(), 1.0)

def test_dominant_label():
    assert dominant([0.0, 0.9, 0.0, 0.0, 0.1])[0] == "happy"

def test_aggregate_distribution():
    out = aggregate([[0, 1, 0, 0, 0], [0, 1, 0, 0, 0], [1, 0, 0, 0, 0]])
    assert out["happy"] == round(2 / 3, 4)
