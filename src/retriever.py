import asyncio

from collections import defaultdict
import psycopg
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pgvector.psycopg import register_vector

from config.database import connection_config
from config.retrieval import get_settings as retrieval_settings
from embedder import embed_query
from reranker import rerank

VECTOR_SQL = """
    SELECT c.chunk_id, d.source_path, c.heading, c.anchor, c.content, 1 - (c.embedding <=> %(embedding)s) AS similarity
    FROM chunks c
    JOIN documents d USING (doc_id)
    ORDER BY c.embedding <=> %(embedding)s
    LIMIT %(limit)s
"""

KEYWORD_SQL = """
    SELECT c.chunk_id, d.source_path, c.heading, c.anchor, c.content, NULL AS similarity
    FROM chunks c 
    JOIN documents d USING (doc_id), CAST(REPLACE(plainto_tsquery('english', %(q)s)::text, '&', '|') AS tsquery) AS search_tsquery
    WHERE c.search_vector @@ search_tsquery 
    ORDER BY ts_rank(c.search_vector, search_tsquery) DESC
    LIMIT %(limit)s
"""

def search(question: str, top_k: int, min_similarity: float, mode: str | None = None, candidates: int | None = None, rrf_k: int | None = None, use_rerank: bool | None = None) -> list[Document]:
    settings = retrieval_settings()
    mode = mode or settings.RETRIEVAL_MODE
    candidates = candidates or settings.RETRIEVAL_CANDIDATES
    rrf_k = rrf_k or settings.RETRIEVAL_RRF_K
    if use_rerank is None: 
        use_rerank = settings.RETRIEVAL_RERANK
    # embedding = embed_query(question)
    # with psycopg.connect(**connection_config) as conn:
    #     register_vector(conn)
    #     rows = conn.execute(VECTOR_SQL, {"embedding": embedding, "top_k": top_k}).fetchall()
    rows = vector_search(question, candidates)
    if not rows or rows[0][5] < min_similarity:
        return []
    rrf_scores = {}
    rerank_scores = {}

    if mode == "vector":
        rows = rows[:candidates if use_rerank else top_k]
    elif mode == "hybrid":
        keyword_rows = keyword_search(question, candidates)
        rows_by_id = {row[0]: row for row in keyword_rows + rows}

        fused = rrf([[row[0] for row in rows], [row[0] for row in keyword_rows]], rrf_k)[:(candidates if use_rerank else top_k)]
        rrf_scores = dict(fused)

        rows = [rows_by_id[chunk_id] for chunk_id, _ in fused]

    if use_rerank:
        reranked_scores = rerank(question, [f"{row[2]}\n{row[4]}" for row in rows])
        ranked = sorted(zip(reranked_scores, rows), key=lambda pair: pair[0], reverse=True)[:top_k]
        rows = [row for _, row in ranked]
        rerank_scores = {row[0]: score for score, row in ranked}

    documents: list[Document] = []
    for chunk_id, source_path, heading, anchor, content, similarity in rows:
        documents.append(Document(page_content=content, metadata={
            "source": f"{source_path}#{anchor}" if anchor else source_path,
            "heading": heading,
            "similarity": round(float(similarity), 4) if similarity is not None else None,
            "rrf_score": rrf_scores.get(chunk_id),
            "rerank_score": rerank_scores.get(chunk_id)
        }))
    return documents


class DocsRetriever(BaseRetriever):
    top_k: int = 5
    min_similarity: float = 0.6

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return search(query, self.top_k, self.min_similarity)

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun
    ) -> list[Document]:
        return await asyncio.to_thread(search, query, self.top_k, self.min_similarity)


def get_retriever() -> DocsRetriever:
    settings = retrieval_settings()
    return DocsRetriever(top_k=settings.RETRIEVAL_TOP_K, min_similarity=settings.RETRIEVAL_MIN_SIMILARITY)


def keyword_search(question: str, limit: int) -> list[tuple]:
    with psycopg.connect(**connection_config) as conn:
        return conn.execute(KEYWORD_SQL, {"q": question, "limit": limit}).fetchall()


def vector_search(question: str, limit: int) -> list[tuple]:
    embedding = embed_query(question)
    with psycopg.connect(**connection_config) as conn:
        register_vector(conn)
        return conn.execute(VECTOR_SQL, {"embedding": embedding, "limit": limit}).fetchall()


def rrf(rankings: list[list[int]], k: int) -> list[tuple[int, float]]:
    scores: dict[int, float] = defaultdict(float)

    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            scores[chunk] += (1.0 / (k + rank))

    return sorted(scores.items(), key = lambda x: (-x[1], x[0]))
