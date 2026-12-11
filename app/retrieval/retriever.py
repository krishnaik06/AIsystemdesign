from langchain_core.vectorstores import VectorStore, VectorStoreRetriever


def get_retriever(vector_store: VectorStore, top_k: int) -> VectorStoreRetriever:
    """Plain similarity search: the `top_k` chunks closest to the question.

    Section 4 upgrades this to hybrid search + reranking. Callers won't change,
    because they only use `retriever.invoke(question)`.
    """
    return vector_store.as_retriever(search_kwargs={"k": top_k})
