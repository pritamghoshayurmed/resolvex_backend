from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "ResolveX Backend"
    app_env: str = "development"
    debug: bool = True
    api_v1_prefix: str = "/v1"
    cors_origins: list[str] = ["http://localhost:5173", "http://localhost:3000"]
    default_org_id: str = "default-org"

    # Neon PostgreSQL
    database_url: str = ""

    # Auth / JWT
    jwt_secret_key: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 30
    refresh_token_expire_days: int = 7

    # AWS & Amazon S3 Vectors
    aws_region: str = "ap-south-1"
    aws_access_key_id: str = ""
    aws_secret_access_key: str = ""
    aws_session_token: str = ""
    s3_bucket: str = ""
    s3_vector_bucket: str = ""
    s3_vector_index: str = "resolvex-kb-chunks"

    # RAG / Embeddings / OpenRouter LLM
    embedding_model_id: str = "amazon.titan-embed-text-v2:0"
    embedding_dimensions: int = 1024
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 150
    openrouter_api_key: str = ""
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    llm_model_id: str = ""

    # LiveKit
    livekit_url: str = ""
    livekit_api_key: str = ""
    livekit_api_secret: str = ""


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings instance."""
    return Settings()
