"""Application configuration loaded from project-root .env and environment variables."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(str(_PROJECT_ROOT / ".env"), ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_env: str = os.getenv("APP_ENV", "development")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    prompt_version: str = os.getenv("PROMPT_VERSION", "v1")

    default_llm_provider: str = os.getenv("DEFAULT_LLM_PROVIDER", "ollama")
    default_llm_model: str = os.getenv("DEFAULT_LLM_MODEL", "llama3.2:latest")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    openai_api_key: str = os.getenv("OPENAI_API_KEY", "")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_thinking_level: str = os.getenv("GEMINI_THINKING_LEVEL", "low")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    openrouter_api_key: str = os.getenv("OPENROUTER_API_KEY", "")

    knowledge_base_path: str = os.getenv("KNOWLEDGE_BASE_PATH", "data/knowledge_base.json")
    auto_ingest_dirs: str = os.getenv("AUTO_INGEST_DIRS", "data/raw_pdfs")
    abstention_threshold: float = float(os.getenv("ABSTENTION_THRESHOLD", "0.15"))

    mongodb_uri: str = os.getenv("MONGODB_URI", "mongodb://127.0.0.1:27017")
    mongodb_db: str = os.getenv("MONGODB_DB", "campus_copilot")
    qa_similarity_threshold: float = float(os.getenv("QA_SIMILARITY_THRESHOLD", "0.72"))
    daily_budget_usd: float = float(os.getenv("DAILY_BUDGET_USD", "5.00"))
    cors_origins: str = os.getenv("CORS_ORIGINS", "*")
    admin_api_key: str = os.getenv("ADMIN_API_KEY", "")
    client_api_key: str = os.getenv("CLIENT_API_KEY", "")
    rate_limit_per_min: int = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
    multilingual_min_latency_sec: float = float(os.getenv("MULTILINGUAL_MIN_LATENCY_SEC", "60.0"))
    enable_verification_pass: bool = os.getenv("ENABLE_VERIFICATION_PASS", "true").lower() == "true"

    @property
    def project_root(self) -> Path:
        return _PROJECT_ROOT

    @property
    def prompts_dir(self) -> Path:
        return Path(__file__).resolve().parent.parent / "prompts"

    def resolve_path(self, rel_or_abs: str) -> Path:
        p = Path(rel_or_abs)
        return p if p.is_absolute() else (_PROJECT_ROOT / p)


@lru_cache
def get_settings() -> Settings:
    return Settings()
