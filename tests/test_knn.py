import numpy as np
from src.knn import KNearestNeighbor
from src import evaluate


def make_classifier():
    knn = KNearestNeighbor()

    X = np.array([
        [0., 0.],
        [3., 4.],
        [6., 8.]
    ])

    y = np.array([0, 1, 2])

    knn.train(X, y)

    return knn


def test_l1_distance():
    knn = make_classifier()
    X = np.array([[0., 0.]])

    expected = [[0., 7., 14.]]

    np.testing.assert_allclose(
        knn.compute_distances(X, metric="l1"),
        expected
    )


def test_l2_distance():
    knn = make_classifier()
    X = np.array([[0., 0.]])

    expected = [[0., 5., 10.]]

    np.testing.assert_allclose(
        knn.compute_distances(X, metric="l2"),
        expected
    )


def test_prediction():
    knn = make_classifier()

    X = np.array([
        [0., 0.],
        [3., 4.]
    ])

    np.testing.assert_array_equal(
        knn.predict(X, k=1),
        [0, 1]
    )


def test_majority_vote():
    knn = KNearestNeighbor()

    X = np.array([[0.], [1.], [2.]])
    y = np.array([0, 1, 1])

    knn.train(X, y)

    np.testing.assert_array_equal(
        knn.predict(np.array([[0.]]), k=3),
        [1]
    )


def test_accuracy():
    y_true = np.array([0, 1, 1, 2])
    y_pred = np.array([1, 1, 1, 1])

    assert np.isclose(
        evaluate.accuracy(y_true, y_pred), 0.5
    )


def test_balanced_accuracy():
    y_true = np.array([0, 1, 1, 2])
    y_pred = np.array([1, 1, 1, 1])

    assert np.isclose(
        evaluate.balanced_accuracy(y_true, y_pred), 1/3
    )