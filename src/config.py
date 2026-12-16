"""Application configuration and environment variable management."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration loaded from environment variables."""

    openai_api_key: str
    chat_model: str = "gpt-4o-mini"
    embedding_model: str = "text-embedding-3-small"


def load_config(override_api_key: str | None = None, override_model: str | None = None) -> AppConfig:
    """Load and validate configuration from environment variables or UI overrides."""
    api_key = (override_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
    chat_model = (override_model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")).strip()
    embedding_model = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small").strip()
    return AppConfig(
        openai_api_key=api_key,
        chat_model=chat_model or "gpt-4o-mini",
        embedding_model=embedding_model or "text-embedding-3-small",
    )
