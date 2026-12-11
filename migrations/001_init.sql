CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    doc_id BIGSERIAL PRIMARY KEY,
    source_path TEXT NOT NULL UNIQUE,
    doc_hash CHAR(64) NOT NULL,
    chunker_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE chunks (
    chunk_id BIGSERIAL PRIMARY KEY,
    doc_id BIGINT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
    chunk_index INT NOT NULL,
    heading TEXT NOT NULL,
    anchor TEXT,
    content TEXT NOT NULL,
    token_count INT NOT NULL,
    embedding VECTOR(384) NOT NULL,
    search_vector TSVECTOR GENERATED ALWAYS AS (
        setweight(to_tsvector('english', heading), 'A') ||
        setweight(to_tsvector('english', content), 'B')
    ) STORED,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT uq_chunks_doc_index UNIQUE (doc_id, chunk_index)
);

CREATE INDEX idx_chunks_embedding ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX idx_chunks_search_vector ON chunks USING gin (search_vector);

CREATE TABLE ingestion_jobs (
    job_id BIGSERIAL PRIMARY KEY,
    status TEXT NOT NULL DEFAULT 'pending',
    files_total INT NOT NULL DEFAULT 0,
    files_done INT NOT NULL DEFAULT 0,
    files_skipped INT NOT NULL DEFAULT 0,
    files_failed INT NOT NULL DEFAULT 0,
    error TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    started_at TIMESTAMPTZ,
    completed_at TIMESTAMPTZ,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT chk_ingestion_jobs_status CHECK (
        status IN ('pending', 'running', 'completed', 'completed_with_errors', 'failed')
    )
);
