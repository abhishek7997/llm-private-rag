import logging
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from chunker import CHUNKER_VERSION, Chunk, chunk_file, iter_markdown_files
from config.chunker import ChunkerConfig, get_settings
from config.database import connection_config
from embedder import embed_documents

logger = logging.getLogger(__name__)

JOB_COLUMNS = """job_id, status, files_total, files_done, files_skipped, files_failed, error,
                 created_at, started_at, completed_at, updated_at"""


def unique_chunks(chunks: list[Chunk]) -> list[Chunk]:
    seen: set[str] = set()
    unique: list[Chunk] = []
    for chunk in chunks:
        if chunk.text not in seen:
            seen.add(chunk.text)
            unique.append(chunk)
    return unique


def ingest_file(conn: psycopg.Connection, path: Path, settings: ChunkerConfig) -> bool:
    source_path = path.relative_to(settings.docs_dir).as_posix()
    content_hash, chunks = chunk_file(path, settings.docs_dir, settings.DOCS_REPO_DIR, settings.CHUNK_MAX_TOKENS)

    current = conn.execute(
        "SELECT doc_hash, chunker_version, embedding_model FROM documents WHERE source_path = %s",
        (source_path,),
    ).fetchone()
    if current == (content_hash, CHUNKER_VERSION, settings.EMBEDDING_MODEL):
        return False

    chunks = unique_chunks(chunks)
    embeddings = embed_documents([chunk.embed_text for chunk in chunks])

    with conn.transaction():
        doc_id = conn.execute(
            """
            INSERT INTO documents (source_path, doc_hash, chunker_version, embedding_model)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (source_path) DO UPDATE
            SET doc_hash = EXCLUDED.doc_hash,
                chunker_version = EXCLUDED.chunker_version,
                embedding_model = EXCLUDED.embedding_model,
                updated_at = now()
            RETURNING doc_id
            """,
            (source_path, content_hash, CHUNKER_VERSION, settings.EMBEDDING_MODEL),
        ).fetchone()[0]
        conn.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO chunks (doc_id, chunk_index, heading, anchor, content, token_count, embedding)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                [(doc_id, index, chunk.heading, chunk.anchor, chunk.text, chunk.token_count, embedding)
                 for index, (chunk, embedding) in enumerate(zip(chunks, embeddings))],
            )
    return True


def run_job(job_id: int) -> None:
    settings = get_settings()
    try:
        paths = list(iter_markdown_files(settings.docs_dir, settings.DOCS_EXCLUDE))
        with psycopg.connect(**connection_config, autocommit=True) as conn:
            register_vector(conn)
            conn.execute(
                """
                UPDATE ingestion_jobs
                SET status = 'running', files_total = %s, started_at = now(), updated_at = now()
                WHERE job_id = %s
                """,
                (len(paths), job_id),
            )

            done = skipped = failed = 0
            for path in paths:
                try:
                    if ingest_file(conn, path, settings):
                        done += 1
                    else:
                        skipped += 1
                except Exception:
                    failed += 1
                    logger.exception("Failed to ingest %s", path)
                conn.execute(
                    """
                    UPDATE ingestion_jobs
                    SET files_done = %s, files_skipped = %s, files_failed = %s, updated_at = now()
                    WHERE job_id = %s
                    """,
                    (done, skipped, failed, job_id),
                )

            current_paths = [path.relative_to(settings.docs_dir).as_posix() for path in paths]
            removed = conn.execute(
                "DELETE FROM documents WHERE NOT (source_path = ANY(%s))", (current_paths,)
            ).rowcount
            if removed:
                logger.info("Removed %s documents that no longer exist", removed)

            status = "failed" if paths and failed == len(paths) else "completed_with_errors" if failed else "completed"
            finish_job(conn, job_id, status, None)
            logger.info("Job %s %s: %s ingested, %s unchanged, %s failed", job_id, status, done, skipped, failed)
    except Exception as error:
        logger.exception("Job %s failed", job_id)
        try:
            with psycopg.connect(**connection_config, autocommit=True) as conn:
                finish_job(conn, job_id, "failed", str(error))
        except psycopg.Error:
            logger.exception("Could not mark job %s as failed", job_id)


def finish_job(conn: psycopg.Connection, job_id: int, status: str, error: str | None) -> None:
    conn.execute(
        """
        UPDATE ingestion_jobs
        SET status = %s, error = %s, completed_at = now(), updated_at = now()
        WHERE job_id = %s
        """,
        (status, error, job_id),
    )


async def create_job() -> int:
    async with await psycopg.AsyncConnection.connect(**connection_config, autocommit=True) as conn:
        cursor = await conn.execute("INSERT INTO ingestion_jobs DEFAULT VALUES RETURNING job_id")
        return (await cursor.fetchone())[0]


async def get_job(job_id: int) -> dict | None:
    async with await psycopg.AsyncConnection.connect(**connection_config, row_factory=dict_row) as conn:
        cursor = await conn.execute(f"SELECT {JOB_COLUMNS} FROM ingestion_jobs WHERE job_id = %s", (job_id,))
        return await cursor.fetchone()


async def fail_interrupted_jobs() -> int:
    async with await psycopg.AsyncConnection.connect(**connection_config, autocommit=True) as conn:
        cursor = await conn.execute(
            """
            UPDATE ingestion_jobs
            SET status = 'failed', error = 'Interrupted by a restart', completed_at = now(), updated_at = now()
            WHERE status IN ('pending', 'running')
            """
        )
        return cursor.rowcount


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    with psycopg.connect(**connection_config, autocommit=True) as conn:
        job_id = conn.execute("INSERT INTO ingestion_jobs DEFAULT VALUES RETURNING job_id").fetchone()[0]
    run_job(job_id)
    with psycopg.connect(**connection_config, row_factory=dict_row) as conn:
        print(conn.execute(f"SELECT {JOB_COLUMNS} FROM ingestion_jobs WHERE job_id = %s", (job_id,)).fetchone())


if __name__ == "__main__":
    main()
