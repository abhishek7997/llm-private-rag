CREATE UNIQUE INDEX uq_ingestion_jobs_one_active ON ingestion_jobs ((true))
    WHERE status IN ('pending', 'running');
