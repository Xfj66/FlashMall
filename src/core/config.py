from functools import lru_cache
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "FlashMall"
    app_env: str = "dev"

    database_url: str = "postgresql+psycopg2://flashmall:flashmall_pwd@127.0.0.1:5432/flashmall"
    redis_url: str = "redis://127.0.0.1:6381/0"
    es_url: str = "http://127.0.0.1:9200"
    es_index: str = "flashmall_products"

    vector_dim: int = 256
    outbox_max_retries: int = 3
    idempotency_ttl_sec: int = 600

    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    llm_model: str = "deepseek-chat"


@lru_cache
def get_settings() -> Settings:
    return Settings()