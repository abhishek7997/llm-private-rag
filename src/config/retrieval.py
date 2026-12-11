from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

class RetrievalConfig(BaseSettings):
    RETRIEVAL_TOP_K: int = Field(default=5, gt=0, le=20)
    RETRIEVAL_MIN_SIMILARITY: float = Field(default=0.6, ge=0, le=1)

    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

@lru_cache
def get_settings():
    return RetrievalConfig()
