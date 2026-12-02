"""Centralized configuration for the MWI RAG Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    """Application settings loaded from environment variables."""

    project_root: Path = PROJECT_ROOT
    dataset_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("DATASET_DIR", "data/mwi_dataset")
    )
    storage_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / os.getenv("STORAGE_DIR", "storage")
    )

    # Free LLM Providers
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "extractive").lower())
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))

    groq_api_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""))
    groq_model: str = field(default_factory=lambda: os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"))

    openrouter_api_key: str = field(default_factory=lambda: os.getenv("OPENROUTER_API_KEY", ""))
    openrouter_model: str = field(
        default_factory=lambda: os.getenv("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
    )

    ollama_base_url: str = field(
        default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    )
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2"))

    # Local embeddings & reranker
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "cross-encoder/ms-marco-MiniLM-L-6-v2")
    )
    use_reranker: bool = field(default_factory=lambda: _env_bool("USE_RERANKER", True))

    # Chunking
    chunk_size: int = 900
    chunk_overlap: int = 180

    # Retrieval & Hallucination Guardrails
    top_k_retrieval: int = field(default_factory=lambda: int(os.getenv("TOP_K_RETRIEVAL", "12")))
    top_k_context: int = field(default_factory=lambda: int(os.getenv("TOP_K_CONTEXT", "8")))
    min_retrieval_score: float = field(
        default_factory=lambda: float(os.getenv("MIN_RETRIEVAL_SCORE", "0.52"))
    )
    max_agent_steps: int = field(default_factory=lambda: int(os.getenv("MAX_AGENT_STEPS", "5")))

    @property
    def documents_dir(self) -> Path:
        return self.dataset_dir / "documents"

    @property
    def db_path(self) -> Path:
        return self.dataset_dir / "database" / "mwi_enterprise.db"

    @property
    def emails_dir(self) -> Path:
        return self.dataset_dir / "emails"

    @property
    def logs_dir(self) -> Path:
        return self.dataset_dir / "logs"

    @property
    def slack_dir(self) -> Path:
        return self.dataset_dir / "slack"


settings = Settings()
