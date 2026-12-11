from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.graph.nodes import make_generate_node, make_retrieve_node
from app.graph.state import RAGState
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from app.providers.vectorstore import get_vector_store
from app.retrieval.retriever import get_retriever


def build_rag_graph(llm: BaseChatModel, retriever: BaseRetriever):
    """Wire the nodes into a graph:  START → retrieve → generate → END"""
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", make_retrieve_node(retriever))
    graph.add_node("generate", make_generate_node(llm))

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def create_rag_graph(settings: Settings):
    """Build the graph with the real components (OpenAI + Chroma) from settings."""
    vector_store = get_vector_store(settings, get_embeddings(settings))
    retriever = get_retriever(vector_store, settings.top_k)
    return build_rag_graph(get_llm(settings), retriever)
