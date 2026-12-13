"""
All settings live here, in ONE place.

Values come from environment variables or the .env file in the project root.
No other module reads os.environ directly. They all do:

    from app.config import get_settings
    settings = get_settings()
"""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[1]  # the project folder

# The retrieval options a request may pick (Section 7: the UI sends them to the API).
# Named once here, so the settings and the API's schemas can never disagree.
RetrievalMode = Literal["vector", "hybrid"]
RerankerName = Literal["none", "llm", "cross-encoder"]
QueryTransform = Literal["none", "rewrite", "multi-query", "hyde", "decompose"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "DocuMind"

    # ---- OpenAI ----
    # SecretStr hides the key when printed or logged: it shows '**********'.
    openai_api_key: SecretStr | None = None
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.0
    embedding_model: str = "text-embedding-3-small"

    # ---- Vector store ----
    vector_store: Literal["chroma", "qdrant"] = "chroma"  # which database to use
    collection_name: str = "documind"  # a "table" of vectors inside the database
    chroma_path: str = "storage/chroma"  # Chroma: folder, relative to the project
    qdrant_url: str | None = None  # Qdrant server, e.g. http://localhost:6333
    qdrant_api_key: SecretStr | None = None  # Qdrant Cloud only
    qdrant_path: str = "storage/qdrant"  # Qdrant without a server: folder on disk

    # ---- Ingestion ----
    # How documents are cut into chunks: "fixed", "recursive" or "markdown" (by section).
    chunk_strategy: Literal["fixed", "recursive", "markdown"] = "markdown"
    chunk_size: int = 800  # max characters per chunk
    chunk_overlap: int = 150  # characters shared by neighbouring chunks
    # Contextual chunks: "off", "headers" (prepend title + section, free)
    # or "llm" (the LLM writes a one-line context per chunk, costs one call per chunk).
    contextual_chunks: Literal["off", "headers", "llm"] = "off"

    # ---- Retrieval ----
    top_k: int = 4  # chunks that finally reach the LLM
    retrieval_mode: RetrievalMode = "hybrid"  # hybrid = vectors + BM25 keywords
    fetch_k: int = 20  # candidates fetched per search, before reranking cuts them to top_k
    # Reranker: "none", "llm" (OpenAI scores the candidates) or "cross-encoder" (a local
    # model, needs `uv sync --extra rerank`).
    reranker: RerankerName = "llm"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # How the question is turned into search queries before searching.
    query_transform: QueryTransform = "rewrite"
    parent_context: bool = False  # send the whole section around each hit, not just the chunk

    # ---- Generation ----
    # Which prompts/rag_answer.<version>.yaml writes the answers: "latest", "v1", "v2"...
    rag_prompt_version: str = "latest"
    # With RERANKER=llm: if even the best chunk scores below this (0-10), reply
    # "I don't know" without asking the LLM to answer.
    min_relevance: float = 3.0

    # ---- API (Section 6) ----
    # If set, every /chat, /documents and /jobs request must send it in the X-API-Key header.
    api_key: SecretStr | None = None
    max_upload_mb: int = 10  # bigger uploads are refused with 413
    upload_dir: str = "data/uploads"  # where uploaded files are kept, relative to the project


@lru_cache
def get_settings() -> Settings:
    """Create the settings once and reuse them everywhere (cached)."""
    return Settings()
