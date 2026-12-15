from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever

from app.auth.access import SCOPE_KEYS
from app.config import Settings
from app.retrieval.filters import Filters, to_native_filter
from app.retrieval.hybrid import HybridRetriever


def get_retriever(vector_store: VectorStore, top_k: int) -> VectorStoreRetriever:
    """Plain similarity search: the `top_k` chunks closest to the question (Sections 1–3)."""
    return vector_store.as_retriever(search_kwargs={"k": top_k})


def make_retriever(vector_store: VectorStore, settings: Settings) -> HybridRetriever:
    """Section 4's first stage: fetch `fetch_k` CANDIDATES (vector or hybrid search).

    Fetching more than we need is deliberate: the reranker then picks the best `top_k`.
    """
    return HybridRetriever(vector_store=vector_store, k=settings.fetch_k,
                           mode=settings.retrieval_mode,
                           required=SCOPE_KEYS if settings.auth == "on" else ())


def retrieve(
    retriever: BaseRetriever, question: str, filters: Filters | None = None
) -> list[Document]:
    """Search, optionally only among chunks whose metadata matches `filters`.

    The filter is translated into the database's own language, then passed to the
    search for this one question (the retriever itself stays unchanged).
    """
    if isinstance(retriever, HybridRetriever):  # it translates the filter itself
        return retriever.invoke(question, filters=filters)
    if not filters:
        return retriever.invoke(question)
    if not isinstance(retriever, VectorStoreRetriever):
        raise TypeError("Metadata filters need a vector store retriever")
    return retriever.invoke(question, filter=to_native_filter(retriever.vectorstore, filters))
