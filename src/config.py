from functools import lru_cache
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # Application
    app_name: str = "enterprise-rag-eval-pipeline"
    environment: Literal["local", "staging", "production"] = "local"

    # Qdrant Vector DB
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "enterprise_docs"

    # Ingestion / Chunking
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=120, ge=0, le=1000)

    # Retrieval & Reranking
    top_k: int = Field(default=10, ge=1, le=50)
    min_score: float = Field(default=0.25, ge=0.0, le=1.0)
    rerank_top_n: int = Field(default=3, ge=1, le=20)
    reranker_provider: Literal["lexical", "none"] = "lexical"

    # Query Cache
    cache_ttl_seconds: int = Field(default=300, ge=0, le=86400)
    cache_max_size: int = Field(default=512, ge=1, le=10000)

    # Provider-Agnostic LLM & Embeddings
    llm_provider: Literal["gemini", "openai", "mock"] = "mock"
    embedding_provider: Literal["gemini", "openai", "mock"] = "mock"

    llm_model: str = "gemini-3.5-flash-lite"
    embedding_model: str = "gemini-embedding-001"
    embedding_dim: int = Field(default=768, ge=64, le=4096)

    gemini_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None

    # Observability (Optional Langfuse)
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_host: str = "https://cloud.langfuse.com"


@lru_cache
def get_settings() -> Settings:
    return Settings()
