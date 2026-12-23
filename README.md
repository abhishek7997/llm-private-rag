# llm-private-rag

Self-hosted retrieval-augmented generation (RAG) service for engineering documentation. Answers are grounded in the docs, cite the exact sections they come from, and stream token by token. The LLM, embedding model and database all run inside your own infrastructure, so no document or question is sent to a third-party API.

![Demo](assets/llm-private-rag-demo-compressed.gif)

## Highlights

| Metric | Result |
|---|---|
| Retrieval quality (hybrid vs. vector-only baseline) | Recall@5 **0.74 → 0.77**, MRR **+10%** |
| Retrieval latency (median) | **74 ms**, halved by connection pooling (144 → 74 ms) |
| Time to first token | **~0.4 s** with streaming |
| Re-indexing unchanged docs | **12x faster** (~5 min → 24 s) via content hashing |
| Corpus | FastAPI docs: 130 pages, 1,343 chunks |

## Key features

- **Hybrid search with Reciprocal Rank Fusion.** Dense vector search (pgvector, HNSW) and Postgres full-text search each return 20 candidates, which are fused by rank, combining semantic matching with exact matching of identifiers such as `CORSMiddleware`.
- **Cited, streamed answers.** Every answer references numbered sources that link to the exact section anchor. Responses stream over Server-Sent Events, with sources delivered before the first token.
- **Hallucination guardrails.** A similarity gate rejects off-topic questions before the LLM is called; a grounded prompt makes the model decline when the sources don't contain the answer.
- **Prompt-injection hardening.** Retrieved text is isolated in delimited blocks and escaped, and the model has no tools or side effects.
- **Idempotent, crash-safe ingestion.** Documents are skipped when their content hash, chunker version and embedding model are unchanged; otherwise their chunks are replaced in a single transaction. Deleted files are pruned from the index.
- **Structure-aware chunking.** Markdown is split along headings into chunks of up to 400 tokens, code blocks are kept intact, and referenced code examples are resolved inline.
- **Background ingestion jobs.** `POST /ingest` returns `202` with a job id; progress and per-file failures are tracked in Postgres, with a database constraint preventing concurrent jobs.
- **Evaluation-driven development.** Every retrieval change was measured on a labelled 40-question set (Recall@5, MRR) before being adopted.
- **Provider-agnostic LLM layer.** Any OpenAI-compatible server (LM Studio, vLLM, Ollama) can be used through configuration; retrieval is exposed as a LangChain `BaseRetriever` and generation as an LCEL chain.
- **Production basics.** Connection pooling, per-request latency logging (retrieval, time to first token, total), liveness and readiness probes, timeouts and retries, versioned SQL migrations, and environment-based configuration.

## Retrieval benchmarks

| Configuration | Recall@5 | MRR | Median latency |
|---|---|---|---|
| Vector search (baseline) | 0.743 | 0.494 | 125 ms |
| **Hybrid search + RRF (default)** | **0.771** | **0.545** | **74 ms** |
| Hybrid + `bge-reranker-base` | 0.800 | 0.549 | 9,346 ms |
| Hybrid + `ms-marco-MiniLM-L-6-v2` | 0.629 | 0.448 | 1,603 ms |

Cross-encoder reranking is available behind a configuration flag. It is disabled by default because on CPU-only hardware it adds about 9 s per query for a single additional hit; the general-purpose MiniLM reranker reduced accuracy on code-heavy documentation.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        A[Markdown docs] --> B[Clean and resolve includes]
        B --> C[Heading-aware chunking]
        C --> D[Embed: bge-small-en-v1.5]
        D --> E[(PostgreSQL + pgvector)]
    end

    subgraph Query
        Q[Question] --> V[Vector search]
        Q --> K[Full-text search]
        V --> F[Reciprocal Rank Fusion]
        K --> F
        F --> G{Relevance gate}
        G -- below threshold --> R[Decline]
        G -- pass --> P[Grounded prompt with numbered sources]
        P --> L[Self-hosted LLM]
        L --> S[SSE stream with citations]
    end

    E -.-> V
    E -.-> K
```

## Tech stack

- **Backend:** Python 3.12, FastAPI, asyncio
- **Database:** PostgreSQL 18, pgvector, psycopg 3
- **LLM and retrieval:** LangChain, sentence-transformers, Gemma 4 E2B (via LM Studio), BAAI bge-small-en-v1.5, bge-reranker-base
- **UI:** Streamlit
- **Tooling:** Docker Compose, uv

## Quick start

Requires Docker, [uv](https://docs.astral.sh/uv/) and an OpenAI-compatible LLM server (for example [LM Studio](https://lmstudio.ai/) serving `google/gemma-4-e2b` on port 1234).

```bash
cp .env.example .env && uv sync
git clone --depth 1 https://github.com/fastapi/fastapi.git data/fastapi
docker compose up -d
uv run python src/migrate.py && uv run python src/ingest.py
uv run uvicorn main:app --app-dir src
uv run streamlit run src/ui/app.py
```

- UI: http://localhost:8501
- API docs: http://localhost:8000/docs

## API

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/ask` | Streams an answer as SSE: `sources` → `token`… → `done` (or `error`) |
| `POST` | `/ingest` | Starts a background ingestion job (`202`; `409` if one is running) |
| `GET` | `/ingest/{job_id}` | Job status and progress |
| `GET` | `/health/live`, `/health/ready` | Liveness and readiness probes |
