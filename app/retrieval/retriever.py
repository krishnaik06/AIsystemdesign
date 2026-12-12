from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore, VectorStoreRetriever

from app.retrieval.filters import Filters, to_native_filter


def get_retriever(vector_store: VectorStore, top_k: int) -> VectorStoreRetriever:
    """Plain similarity search: the `top_k` chunks closest to the question.

    Section 4 upgrades this to hybrid search + reranking. Callers won't change,
    because they only use `retriever.invoke(question)`.
    """
    return vector_store.as_retriever(search_kwargs={"k": top_k})


def retrieve(
    retriever: BaseRetriever, question: str, filters: Filters | None = None
) -> list[Document]:
    """Search, optionally only among chunks whose metadata matches `filters`.

    The filter is translated into the database's own language, then passed to the
    search for this one question (the retriever itself stays unchanged).
    """
    if not filters:
        return retriever.invoke(question)
    if not isinstance(retriever, VectorStoreRetriever):
        raise TypeError("Metadata filters need a vector store retriever")
    return retriever.invoke(question, filter=to_native_filter(retriever.vectorstore, filters))
