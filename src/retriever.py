import asyncio

import psycopg
from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pgvector.psycopg import register_vector

from config.database import connection_config
from config.retrieval import get_settings
from embedder import embed_query

SEARCH_SQL = """
    SELECT d.source_path, c.heading, c.anchor, c.content, 1 - (c.embedding <=> %(embedding)s) AS similarity
    FROM chunks c
    JOIN documents d USING (doc_id)
    ORDER BY c.embedding <=> %(embedding)s
    LIMIT %(top_k)s
"""


def search(question: str, top_k: int, min_similarity: float) -> list[Document]:
    embedding = embed_query(question)
    with psycopg.connect(**connection_config) as conn:
        register_vector(conn)
        rows = conn.execute(SEARCH_SQL, {"embedding": embedding, "top_k": top_k}).fetchall()

    documents: list[Document] = []
    for source_path, heading, anchor, content, similarity in rows:
        if similarity < min_similarity:
            continue
        documents.append(Document(page_content=content, metadata={
            "source": f"{source_path}#{anchor}" if anchor else source_path,
            "heading": heading,
            "similarity": round(float(similarity), 4),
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
    settings = get_settings()
    return DocsRetriever(top_k=settings.RETRIEVAL_TOP_K, min_similarity=settings.RETRIEVAL_MIN_SIMILARITY)
