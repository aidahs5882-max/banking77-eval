"""Tests for the adapter maths.

No model is loaded here. The embeddings are hand-written vectors whose
nearest centroid is obvious by eye, so the expected answers are checkable
without running anything.
"""

import numpy as np
import pytest

from src.adapters import build_centroids, classify, l2_normalise


def test_l2_normalise_makes_rows_unit_length():
    out = l2_normalise(np.array([[3.0, 4.0], [0.0, 2.0]]))
    assert np.allclose(np.linalg.norm(out, axis=1), [1.0, 1.0])


def test_l2_normalise_leaves_zero_rows_alone():
    out = l2_normalise(np.array([[0.0, 0.0]]))
    assert np.allclose(out, [[0.0, 0.0]])  # no division by zero


def test_build_centroids_averages_each_label():
    embeddings = np.array([[2.0, 0.0], [0.0, 2.0], [0.0, 4.0]])
    order, centroids = build_centroids(embeddings, ["a", "b", "b"])
    assert order == ["a", "b"]
    # "a" points along x, "b" averages to (0, 3) and normalises to (0, 1)
    assert np.allclose(centroids[0], [1.0, 0.0])
    assert np.allclose(centroids[1], [0.0, 1.0])


def test_build_centroids_sorts_labels():
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]])
    order, _ = build_centroids(embeddings, ["zebra", "aardvark"])
    assert order == ["aardvark", "zebra"]


def test_build_centroids_rejects_empty_training_set():
    with pytest.raises(ValueError):
        build_centroids(np.zeros((0, 3)), [])


def test_build_centroids_rejects_length_mismatch():
    with pytest.raises(ValueError):
        build_centroids(np.zeros((2, 3)), ["a"])


def test_classify_picks_the_nearest_centroid():
    order = ["left", "up"]
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]])
    label, confidence = classify(np.array([0.9, 0.1]), order, centroids)
    assert label == "left"
    assert 0.0 <= confidence <= 1.0


def test_classify_is_confident_when_one_centroid_is_far_closer():
    order = ["left", "up"]
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]])
    _, confident = classify(np.array([1.0, 0.0]), order, centroids)
    _, unsure = classify(np.array([1.0, 0.95]), order, centroids)
    assert confident > unsure


def test_classify_is_near_chance_on_a_tie():
    order = ["left", "up"]
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]])
    _, confidence = classify(np.array([1.0, 1.0]), order, centroids)
    assert confidence == pytest.approx(0.5)


def test_classify_rejects_non_positive_temperature():
    with pytest.raises(ValueError):
        classify(
            np.array([1.0, 0.0]), ["a"], np.array([[1.0, 0.0]]), temperature=0.0
        )


def test_temperature_controls_confidence():
    order = ["left", "up"]
    centroids = np.array([[1.0, 0.0], [0.0, 1.0]])
    point = np.array([1.0, 0.6])
    _, cold = classify(point, order, centroids, temperature=0.01)
    _, warm = classify(point, order, centroids, temperature=1.0)
    # lower temperature sharpens the softmax, so the model claims more
    assert cold > warm
