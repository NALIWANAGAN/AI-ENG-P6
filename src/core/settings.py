from typing import Literal
from pydantic import SecretStr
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

    RUNNING_LOCALLY: bool = False
    
    LLM_PROVIDER_URL: str = "https://openrouter.ai/api/v1"
    LLM_API_KEY: SecretStr | None = SecretStr("provide_a_value")
    VLM_MODEL_NAME: str = "nvidia/nemotron-3.5-super-vl:free"
    
    EMBEDDING_MODEL_PROVIDER_URL: str = "https://openrouter.ai/api/v1"
    EMBEDDING_MODEL_API_KEY: SecretStr | None = SecretStr("provide_a_value")
    EMBEDDING_MODEL_NAME: str = "qwen/qwen3-embedding-8b:free"
    
    DUCKDB_NAME: str = "tabular_store.duckdb"
    
    # QDrant db
    QDRANT_API_KEY: SecretStr | None = SecretStr("provide_a_value")
    QDRANT_CLUSTER_ENDPOINT: str | None = SecretStr("provide_a_value")
    
    # STORAGE - compatible to local s3 (via MinIo) and Supabase cloud or self hosted
    S3_SERVICE_PROTOCOL: str = "s3"
    S3_ENDPOINT_URL: str = "http://127.0.0" 
    S3_ACCESS_KEY: SecretStr | None = SecretStr("provide_a_value")
    S3_SECRET_KEY: SecretStr | None = SecretStr("provide_a_value")
    S3_BUCKET_NAME: str = "project-storage"
    S3_REGION: str = "local"


settings = Settings()
