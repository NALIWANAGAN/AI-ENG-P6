from typing import Literal
from pydantic import PostgresDsn, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore"
    )

    APP_NAME: str = "hybrid-agentic-rag"
    DEBUG: bool = True
    ENVIRONMENT: Literal["dev", "prod", "test"] = "dev"
    LOG_LEVEL: str = "INFO"
    
    API_DOCS_URL: str =  "/something"
    API_REDOC_URL: str =  "/something"
    OPENAPI_URL: str =  "/something.json"

    RUNNING_LOCALLY: bool = False
    
    LLM_PROVIDER_URL: str = "https://openrouter.ai/api/v1"
    LLM_API_KEY: SecretStr | None = SecretStr("provide_a_value")
    VLM_MODEL_NAME: str = "nvidia/nemotron-3.5-super-vl:free"
    
    ROUTER_MODEL_NAME: str = "Xenova/bart-large-mnli"
    ROUTER_ONNX_FILE: str = "onnx/model_int8.onnx"
    ROUTER_MIN_CONFIDENCE: float = 0.30
    
    MAIN_LLM_MODEL_NAME: str = "nvidia/nemotron-3.5-lightning:free"
    
    EMBEDDING_MODEL_PROVIDER_URL: str = "https://openrouter.ai/api/v1"
    EMBEDDING_MODEL_API_KEY: SecretStr | None = SecretStr("provide_a_value")
    EMBEDDING_MODEL_NAME: str = "qwen/qwen3-embedding-8b"
    
    RERANKER_MODEL_PROVIDER_URL: str = "https://openrouter.ai/api/v1/rerank"
    RERANKER_PROVIDER: str = "cohere"
    RERANKER_MODEL_API_KEY: SecretStr | None = None 
    RERANKER_MODEL_MODEL_NAME: str = "nvidia/nemotron-3.5-rerank-8b:free"
    RERANKER_MIN_SCORE: float = 0.30
    RERANKER_RELATIVE_RATIO: float = 0.50
    
    DUCKDB_NAME: str = "tabular_store.duckdb"
    
    # QDrant db
    QDRANT_API_KEY: SecretStr | None = SecretStr("provide_a_value")
    QDRANT_CLUSTER_ENDPOINT: str | None = None
    
    # Postgres - Supabase or cloud-based compatible
    DATABASE_URL: str | None = None
    TEST_DATABASE_URL: str | None = None
    
    # STORAGE - compatible to local s3 (via MinIo) and Supabase cloud or self hosted
    S3_SERVICE_PROTOCOL: str = "s3"
    S3_ENDPOINT_URL: str | None = "http://127.0.0.1:9000"
    S3_ACCESS_KEY: SecretStr | None = SecretStr("provide_a_value")
    S3_SECRET_KEY: SecretStr | None = SecretStr("provide_a_value")
    S3_BUCKET_NAME: str = "project-storage"
    S3_REGION: str = "local"
    
    # CACHE - REDIS compatible to local or remote (upstash)
    REDIS_URL: str | None = None
    REDIS_KEY: SecretStr | None = None
    
    EXPIRES_IN: int = 3600

    @property
    def async_database_url(self) -> str:
        url = (
            self.TEST_DATABASE_URL
            if self.ENVIRONMENT == "test" and self.TEST_DATABASE_URL
            else self.DATABASE_URL
        )
        if not url:
            raise ValueError("DATABASE_URL is not configured.")
        if url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+asyncpg://", 1)
        elif url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+asyncpg://", 1)
        # Strip ?schema=... if present to avoid driver issues with asyncpg
        if "?schema=" in url:
            url = url.split("?schema=")[0]
        return url


settings = Settings()
