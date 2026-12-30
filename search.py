"""Semantic search and recommendations over the FAQ vectors."""
import numpy as np


def top_k(query_vec: np.ndarray, doc_vecs: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """Return (row_index, score) for the k most similar documents."""
    scores = doc_vecs @ query_vec
    best = np.argsort(scores)[::-1][:k]
    return [(int(i), float(scores[i])) for i in best]


def recommend(index: int, doc_vecs: np.ndarray, k: int = 3) -> list[tuple[int, float]]:
    """'Related questions': nearest neighbours of one document, excluding itself."""
    hits = top_k(doc_vecs[index], doc_vecs, k + 1)
    return [(i, s) for i, s in hits if i != index][:k]
