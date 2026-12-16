"""The full ingestion pipeline: load → chunk → add metadata (+ context) → embed + store."""

import hashlib
import uuid
from datetime import date
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.vectorstores import VectorStore

from app.auth.users import EVERYONE, check_name
from app.config import ROOT, Settings
from app.guardrails.documents import screen_chunks
from app.ingestion.chunker import split_documents
from app.ingestion.contextual import add_headers, add_llm_context
from app.ingestion.loaders import LoadOptions, load_path


def chunk_id(chunk: Document) -> str:
    """A stable id from where the chunk came from and what it says.

    Ingesting the same file twice gives the same ids, so chunks are
    overwritten instead of duplicated (the pipeline is "idempotent").
    Written as a UUID, the id format every vector database accepts (Qdrant requires it).

    Section 11: the tenant is part of the id. Two companies can both upload "handbook.pdf":
    without it, the second upload would OVERWRITE the first one's chunks.
    """
    meta = chunk.metadata
    where = [meta.get(key, "") for key in ("tenant", "source", "page", "row", "section",
                                           "table", "figure", "start_index")]
    key = "|".join([*map(str, where), chunk.page_content])
    return str(uuid.UUID(hashlib.sha256(key.encode("utf-8")).hexdigest()[:32]))


def image_folder(settings: Settings, tenant: str) -> Path:
    """Section 11: each tenant's pictures in their own folder (GET /images checks it)."""
    return ROOT / settings.image_dir / tenant


def load_options(settings: Settings, llm: BaseChatModel | None = None,
                 describe_images: bool = True, tenant: str | None = None) -> LoadOptions:
    """Section 10: PDF_PARSER and IMAGE_DESCRIPTIONS → how the loaders read PDFs and images."""
    image_dir = image_folder(settings, tenant or settings.default_tenant)
    if not describe_images or settings.image_descriptions == "off":
        return LoadOptions(settings.pdf_parser, None, image_dir)
    from app.generation.generator import describe_image
    from app.providers.llm import get_llm

    # VISION_MODEL set: that model. Otherwise the LLM we were given (tests: a fake).
    vision = None if settings.vision_model else llm

    def describe(image: bytes, mime: str, context: str) -> str:
        nonlocal vision
        if vision is None:  # made at the first image: no images, no model needed
            vision = get_llm(settings, settings.vision_model or None)
        return describe_image(vision, image, mime, context)

    return LoadOptions(settings.pdf_parser, describe, image_dir)


def chunk_path(path: str | Path, settings: Settings) -> list[Document]:
    """Load and chunk, without storing. Handy for inspecting and comparing strategies.

    Free: images are not described here (that needs a vision model call per image)."""
    documents = load_path(path, load_options(settings, describe_images=False))
    return split_documents(
        documents, settings.chunk_size, settings.chunk_overlap, settings.chunk_strategy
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
        return add_llm_context(chunks, documents, llm, settings.max_concurrency)  # Section 15
    return chunks


def prepare(path: str | Path, settings: Settings, llm: BaseChatModel | None = None, *,
            tenant: str | None = None, group: str = EVERYONE) -> list[Document]:
    """Load, chunk, add context, screen and stamp everything at `path`: the chunks, ready
    to be embedded and stored (Section 17: the index decides which of them to store).

    Section 11: every chunk is stamped with its tenant (default: DEFAULT_TENANT) and the
    group that may read it. Searches filter on both (app/auth/access.py).
    Section 14: every chunk is screened for instructions aimed at the model
    (SCAN_DOCUMENTS): suspicious ones are flagged, or dropped.
    """
    tenant = check_name(tenant or settings.default_tenant, "tenant")
    group = check_name(group, "group")
    documents = load_path(path, load_options(settings, llm, tenant=tenant))
    chunks = split_documents(
        documents, settings.chunk_size, settings.chunk_overlap, settings.chunk_strategy
    )
    chunks = add_context(chunks, documents, settings, llm)
    # Section 14: documents are untrusted. Clean them, flag (or drop) the ones that give
    # the model instructions, before they can reach any prompt.
    chunks = screen_chunks(chunks, settings.scan_documents)
    today = date.today().isoformat()
    for chunk in chunks:
        chunk.metadata.update(ingested_at=today, tenant=tenant, group=group)
    return chunks


def ingest(path: str | Path, vector_store: VectorStore, settings: Settings,
           llm: BaseChatModel | None = None, *, tenant: str | None = None,
           group: str = EVERYONE) -> int:
    """Load, chunk and store everything at `path`. Returns the number of chunks stored.

    Section 17: this adds, it never removes. Ingest a CHANGED file and its old chunks stay
    next to the new ones. app/ingestion/index.py (index_file) does it properly.
    """
    chunks = prepare(path, settings, llm, tenant=tenant, group=group)
    if chunks:
        # The vector store embeds the chunks for us, using its embedding model.
        vector_store.add_documents(chunks, ids=[chunk_id(c) for c in chunks])
    return len(chunks)
