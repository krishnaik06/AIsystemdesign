"""The full ingestion pipeline: load → chunk → embed + store."""

import hashlib
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from app.config import Settings
from app.ingestion.chunker import split_documents
from app.ingestion.loaders import load_path


def chunk_id(chunk: Document) -> str:
    """A stable id from where the chunk came from and what it says.

    Ingesting the same file twice gives the same ids, so chunks are
    overwritten instead of duplicated (the pipeline is "idempotent").
    """
    meta = chunk.metadata
    key = "|".join(
        [str(meta.get("source")), str(meta.get("page", "")), str(meta.get("start_index")),
         chunk.page_content]
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]


def ingest(path: str | Path, vector_store: VectorStore, settings: Settings) -> int:
    """Load, chunk and store everything at `path`. Returns the number of chunks stored."""
    documents = load_path(path)
    chunks = split_documents(documents, settings.chunk_size, settings.chunk_overlap)
    if chunks:
        # The vector store embeds the chunks for us, using its embedding model.
        vector_store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    return len(chunks)
