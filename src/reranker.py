from functools import lru_cache
from sentence_transformers import CrossEncoder

from config.retrieval import get_settings as retrieval_settings

@lru_cache
def get_reranker() -> CrossEncoder:
    return CrossEncoder(retrieval_settings().RERANKER_MODEL, device="cpu")


def rerank(question: str, texts: list[str]) -> list[float]:
    pairs = [(question, text) for text in texts]
    rerank_scores = get_reranker().predict(pairs, batch_size=16, show_progress_bar=False)
    return rerank_scores.tolist()
