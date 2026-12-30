"""Turns text into vectors. Every other module works on these vectors."""
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class Embedder:
    def __init__(self, model_name: str = MODEL_NAME) -> None:
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        # Unit-length vectors, so a dot product IS the cosine similarity.
        return self.model.encode(texts, normalize_embeddings=True)
