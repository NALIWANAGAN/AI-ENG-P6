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
    LLM_API_KEY: SecretStr | None = None
    VLM_MODEL_NAME: str = "nvidia/nemotron-3.5-super-vl:free"
    
    EMBEDDING_MODEL_PROVIDER_URL: str = "https://openrouter.ai/api/v1"
    EMBEDDING_MODEL_API_KEY: SecretStr | None = None
    EMBEDDING_MODEL_NAME: str = "qwen/qwen3-embedding-8b:free"
    
    DUCKDB_NAME: str = "tabular_store.duckdb"
    
    # QDrant db
    QDRANT_API_KEY: SecretStr | None = None
    QDRANT_CLUSTER_ENDPOINT: str | None = None


settings = Settings()
