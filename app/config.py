"""
All settings live here, in ONE place.

Values come from environment variables or the .env file in the project root.
No other module reads os.environ directly. They all do:

    from app.config import get_settings
    settings = get_settings()
"""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "DocuMind"

    # ---- OpenRouter ----
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    llm_model: str = "nvidia/nemotron-3.5-super-vl:free"
    temperature: float = 0.0
    embedding_model: str = "openai/text-embedding-3-small"

    # ---- Vector store ----
    chroma_path: str = "storage/chroma"
    collection_name: str = "documind"

    # ---- RAG ----
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 4


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere (cached)."""
    return Settings()