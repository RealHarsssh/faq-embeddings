"""Fast tests with hand-made vectors, so no model download is needed."""
import numpy as np

from classifier import classify
from search import recommend, top_k

DOCS = np.array([[1.0, 0.0], [0.8, 0.6], [0.0, 1.0]])


def test_top_k_orders_by_similarity() -> None:
    assert [i for i, _ in top_k(np.array([1.0, 0.0]), DOCS, 3)] == [0, 1, 2]


def test_recommend_excludes_itself() -> None:
    assert [i for i, _ in recommend(0, DOCS, 2)] == [1, 2]


def test_classify_and_unknown() -> None:
    labels = ["a", "b"]
    vecs = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert classify(np.array([0.0, 1.0]), vecs, labels, 0.2)[0] == "b"
    assert classify(np.array([-1.0, 0.0]), vecs, labels, 0.2)[0] == "Unknown"
