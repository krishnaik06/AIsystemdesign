"""The full ingestion pipeline: load → chunk → add metadata (+ context) → embed + store."""

import hashlib
import uuid
from datetime import date
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from app.config import Settings
from app.ingestion.chunker import split_documents
from app.ingestion.contextual import add_headers, add_llm_context
from app.ingestion.loaders import load_path


def chunk_id(chunk: Document) -> str:
    """A stable id from where the chunk came from and what it says.

    Ingesting the same file twice gives the same ids, so chunks are
    overwritten instead of duplicated (the pipeline is "idempotent").
    Written as a UUID, the id format every vector database accepts (Qdrant requires it).
    """
    meta = chunk.metadata
    where = [meta.get(key, "") for key in ("source", "page", "row", "section", "start_index")]
    key = "|".join([*map(str, where), chunk.page_content])
    return str(uuid.UUID(hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]))


def chunk_path(path: str | Path, settings: Settings) -> list[Document]:
    """Load and chunk, without storing. Handy for inspecting and comparing strategies."""
    return split_documents(
        load_path(path), settings.chunk_size, settings.chunk_overlap, settings.chunk_strategy
    )


def add_context(chunks: list[Document], documents: list[Document], settings: Settings,
                llm: BaseChatModel | None = None) -> list[Document]:
    """Prefix each chunk with its context line, as CONTEXTUAL_CHUNKS says (Section 4)."""
    if settings.contextual_chunks == "headers":
        return add_headers(chunks)
    if settings.contextual_chunks == "llm":
        if llm is None:
            from app.providers.llm import get_llm

            llm = get_llm(settings)
        return add_llm_context(chunks, documents, llm)
    return chunks


def ingest(path: str | Path, vector_store: VectorStore, settings: Settings,
           llm: BaseChatModel | None = None) -> int:
    """Load, chunk and store everything at `path`. Returns the number of chunks stored."""
    documents = load_path(path)
    chunks = split_documents(
        documents, settings.chunk_size, settings.chunk_overlap, settings.chunk_strategy
    )
    chunks = add_context(chunks, documents, settings, llm)
    today = date.today().isoformat()
    for chunk in chunks:
        chunk.metadata["ingested_at"] = today
    if chunks:
        # The vector store embeds the chunks for us, using its embedding model.
        vector_store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    return len(chunks)
