from functools import lru_cache
from psycopg_pool import ConnectionPool
from pgvector.psycopg import register_vector

from config.database import connection_config

@lru_cache
def get_pool():
    pool = ConnectionPool(
        kwargs=connection_config,
        min_size=2,
        max_size=10,
        configure=register_vector,
        open=False
    )
    pool.open()
    return pool
