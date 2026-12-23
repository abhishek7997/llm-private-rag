from contextlib import asynccontextmanager
from fastapi import BackgroundTasks, FastAPI, HTTPException, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from answer import answer_events, to_sse
from config.chunker import get_settings as chunker_settings
from config.database import get_settings as db_settings
from config.llm_server import get_settings as llm_settings
from config.retrieval import get_settings as retrieval_settings
from embedder import get_model
from health import check_postgres, check_llm
from ingest import create_job, fail_interrupted_jobs, get_job, run_job
from db import get_pool
import asyncio
import logging
import psycopg

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    db_settings()
    llm_settings()
    chunker_settings()
    retrieval_settings()
    await asyncio.to_thread(get_pool().wait)
    await asyncio.to_thread(get_model)
    try:
        interrupted = await fail_interrupted_jobs()
        if interrupted:
            logger.warning("Marked %s interrupted ingestion jobs as failed", interrupted)
    except psycopg.Error:
        logger.exception("Could not clean up interrupted ingestion jobs")
    yield

    get_pool().close()

app = FastAPI(lifespan=lifespan)

class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)

@app.get("/health/ready")
async def ready(response: Response):
    postgres_live, llm_live = await asyncio.gather(check_postgres(), check_llm())

    if postgres_live and llm_live:
        return { "status": "success"}

    response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return {
        "status": "unavailable",
        "checks": {
            "postgres": "ok" if postgres_live else "unreachable",
            "llm": "ok" if llm_live else "unreachable"
        }
    }

@app.get("/health/live")
async def live():
    return {"status":"live"}

@app.post("/ingest", status_code=status.HTTP_202_ACCEPTED)
async def start_ingest(background_tasks: BackgroundTasks):
    try:
        job_id = await create_job()
    except psycopg.errors.UniqueViolation:
        raise HTTPException(status.HTTP_409_CONFLICT, "An ingestion job is already pending or running")
    background_tasks.add_task(run_job, job_id)
    return {"job_id": job_id, "status": "pending"}

@app.get("/ingest/{job_id}")
async def ingest_status(job_id: int):
    job = await get_job(job_id)
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Job not found")
    return job

@app.post("/ask")
async def ask(request: AskRequest):
    async def stream():
        async for event, data in answer_events(request.question):
            yield to_sse(event, data)

    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
