from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from app.config import ROOT, Settings


def get_vector_store(settings: Settings, embeddings: Embeddings) -> Chroma:
    """The vector database: Chroma, saved to a folder so data survives restarts."""
    return Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(ROOT / settings.chroma_path),
        collection_metadata={"hnsw:space": "cosine"},  # compare vectors by angle
    )
