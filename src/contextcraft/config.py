"""Application settings loaded from environment variables.

Uses pydantic-settings so every value can be overridden via env vars
prefixed with ``CONTEXTCRAFT_``.  A ``.env`` file in the project root
is loaded automatically.

Railway and other hosts often set ``DATABASE_URL`` without the prefix;
that alias is accepted for ``database_url``.
"""

from __future__ import annotations

from typing import Annotated, Literal, Self

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

from contextcraft.security import validate_ollama_base_url

OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"  # 1536 dims, matches VECTOR(1536)
# Gemini embedding model names, current and old, that must never reach OpenAI.
GEMINI_EMBEDDING_NAMES = ("gemini", "text-embedding-004", "embedding-001")

# Gemini chat models a single question may opt into (`ask --model`, POST /ask "model").
GeminiChatModel = Literal["gemini-3.5-flash-lite", "gemini-4-hydrogen"]


class Settings(BaseSettings):
    """Central configuration for ContextCraft."""

    model_config = SettingsConfigDict(
        env_prefix="CONTEXTCRAFT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_version: str = "0.4.1"

    # --- Database --------------------------------------------------------
    database_url: str = Field(
        default="postgresql://contextcraft:contextcraft@localhost:5432/contextcraft",
        validation_alias=AliasChoices("CONTEXTCRAFT_DATABASE_URL", "DATABASE_URL"),
    )

    db_min_connections: int = 2
    db_max_connections: int = 20  # sized for concurrent indexing + API serving

    # --- Embeddings ------------------------------------------------------
    embedding_provider: str = "gemini"  # "openai" | "gemini"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    embedding_model: str = "gemini-embedding-2"  # Gemini default
    embedding_batch_size: int = 100
    embedding_max_concurrent: int = 5
    # Gemini: estimated tokens sent in any 60 s. Free tier: 30,000, minus a 10% margin.
    embedding_tokens_per_minute: int = Field(default=27_000, gt=0)

    # --- LLM -------------------------------------------------------------
    llm_provider: str = "gemini"  # "openai" | "anthropic" | "ollama" | "gemini"
    openai_chat_model: str = "gpt-4o"
    gemini_chat_model: str = "gemini-3.5-flash-lite"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5-coder:7b"
    # Allow non-localhost Ollama hosts (SSRF risk — trusted deployments only).
    ollama_allow_remote: bool = False

    # --- Search & Reranking ----------------------------------------------
    search_top_k: int = 10
    max_context_tokens: int = 20_000
    # RRF score multiplier for chunks from test files (1.0 = no penalty).
    test_chunk_penalty: float = Field(default=0.5, ge=0.0, le=1.0)

    rerank_enabled: bool = True
    cohere_api_key: str = ""
    rerank_model: str = "rerank-v5.0-pro"  # or "rerank-v5.0-fast" for lower latency

    # --- Indexing --------------------------------------------------------
    max_chunk_tokens: int = 800
    default_ignore_patterns: list[str] = [
        "node_modules",
        ".git",
        "__pycache__",
        "*.pyc",
        "dist",
        "build",
        "*.min.js",
        "*.lock",
        ".venv",
        "venv",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
    ]

    # --- API -------------------------------------------------------------
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    allowed_origins: Annotated[list[str], NoDecode] = Field(
        default_factory=lambda: ["http://localhost:3000", "http://127.0.0.1:3000"]
    )
    # POST /index: bearer token required when set; otherwise only paths inside
    # allowed_index_roots (comma-separated) may be indexed. Neither set → disabled.
    api_token: str = ""
    allowed_index_roots: Annotated[list[str], NoDecode] = Field(default_factory=list)

    # --- Logging ---------------------------------------------------------
    log_level: str = "INFO"

    @field_validator("allowed_origins", "allowed_index_roots", mode="before")
    @classmethod
    def parse_allowed_origins(cls, value: str | list[str]) -> list[str]:
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @model_validator(mode="after")
    def embedding_model_for_provider(self) -> Self:
        """OpenAI gets its own default and never a Gemini model name."""
        if self.embedding_provider == "openai":
            if "embedding_model" not in self.model_fields_set:
                self.embedding_model = OPENAI_EMBEDDING_MODEL
            elif self.embedding_model.startswith(GEMINI_EMBEDDING_NAMES):
                raise ValueError(
                    f"CONTEXTCRAFT_EMBEDDING_MODEL={self.embedding_model} is a Gemini embedding "
                    "model; with CONTEXTCRAFT_EMBEDDING_PROVIDER=openai set an OpenAI model "
                    f"or leave it unset for {OPENAI_EMBEDDING_MODEL}"
                )
        return self

    @model_validator(mode="after")
    def validate_ollama_url(self) -> Self:
        self.ollama_base_url = validate_ollama_base_url(
            self.ollama_base_url,
            allow_remote=self.ollama_allow_remote,
        )
        return self


# Singleton — import this everywhere
settings = Settings()
