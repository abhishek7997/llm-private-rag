from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

from config.chunker import get_settings

EMBEDDING_DIM = 384
BATCH_SIZE = 32
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def get_model() -> SentenceTransformer:
    return SentenceTransformer(get_settings().EMBEDDING_MODEL, device="cpu")


def embed_documents(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
    return get_model().encode(texts, batch_size=BATCH_SIZE, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)


def embed_query(question: str) -> np.ndarray:
    return get_model().encode(QUERY_PREFIX + question, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)
