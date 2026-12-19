"""Central configuration (Pydantic Settings). All tunables live here."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CLAUSEGUARD_", env_file=".env", extra="ignore")

    qdrant_url: str = "http://localhost:6333"
    qdrant_mode: str = "auto"  # auto | server | memory
    collection_name: str = "clauseguard_chunks"

    embedder: str = "hashing"  # hashing | sentence-transformers
    embedding_model: str = "BAAI/bge-m3"
    embedding_dim: int = 384

    reranker: str = "lexical"  # lexical | cross-encoder
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    min_rerank_score: float = 0.18
    min_coverage: float = 0.35  # IDF-weighted query-token coverage gate

    llm_provider: str = "stub"  # stub | openai | gemini | ollama
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 3

    cache_ttl_seconds: int = 3600
    redis_url: str = ""

    child_chunk_tokens: int = 400
    parent_chunk_tokens: int = 1200
    hybrid_top_k: int = 30
    final_top_k: int = 5

    log_level: str = "INFO"
    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def raw_official_dir(self) -> Path:
        """Downloaded official PDFs (scripts/fetch_official.py)."""
        return self.data_dir / "raw_official"

    @property
    def upload_dir(self) -> Path:
        """User-uploaded documents (persisted on disk, re-indexed on boot)."""
        return self.data_dir / "uploads"

    max_upload_mb: int = 25


@lru_cache
def get_settings() -> Settings:
    return Settings()
