from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class LLMConfig(BaseSettings):
    LLM_BASE_URL: str
    LLM_MODEL_API: str
    LLM_TIMEOUT: int

    LLM_MODEL: str = "google/gemma-4-e2b"
    LLM_API_KEY: SecretStr = SecretStr("lm-studio")
    LLM_TEMPERATURE: float = Field(default=0.1, ge=0, le=2)
    LLM_MAX_TOKENS: int = Field(default=768, gt=0)
    LLM_REASONING_EFFORT: str | None = "none"
    LLM_ANSWER_TIMEOUT: float = Field(default=120, gt=0)

    model_config = SettingsConfigDict(env_file='.env', env_file_encoding='utf-8', extra='ignore')

@lru_cache
def get_settings():
    return LLMConfig()
