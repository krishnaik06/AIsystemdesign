from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import END, START, StateGraph

from app.config import Settings
from app.graph.nodes import (
    make_chat_node,
    make_generate_node,
    make_rerank_node,
    make_retrieve_node,
    make_route_node,
    make_transform_node,
    pick_route,
)
from app.graph.state import ChatState
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from app.providers.vectorstore import get_vector_store
from app.retrieval.corpus import Corpus
from app.retrieval.parents import ParentExpander
from app.retrieval.reranker import Reranker, get_reranker
from app.retrieval.retriever import make_retriever


def build_graph(
    llm: BaseChatModel,
    retriever: BaseRetriever,
    *,
    query_transform: str = "none",
    reranker: Reranker | None = None,
    top_k: int | None = None,
    parents: ParentExpander | None = None,
    prompt_version: str = "latest",
    min_relevance: float | None = None,
):
    """Wire the nodes into a graph:

    START → route ─┬─ "chat" ─────► chat ──────────────────────────────────────► END
                   └─ "documents" ─► transform → retrieve → rerank → generate ──► END

    With the defaults, transform and rerank pass things through unchanged (Section 3's
    behaviour). create_graph() switches them on from the settings. generate answers with
    the chosen version of prompts/rag_answer.*.yaml, as a structured RagAnswer.
    """
    graph = StateGraph(ChatState)

    graph.add_node("route", make_route_node(llm))
    graph.add_node("chat", make_chat_node(llm))
    graph.add_node("transform", make_transform_node(llm, query_transform))
    graph.add_node("retrieve", make_retrieve_node(retriever))
    graph.add_node("rerank", make_rerank_node(reranker, top_k, parents))
    graph.add_node("generate", make_generate_node(llm, prompt_version, min_relevance))

    graph.add_edge(START, "route")
    # A conditional edge: pick_route(state) returns the name of the next node.
    graph.add_conditional_edges("route", pick_route, ["chat", "transform"])
    graph.add_edge("chat", END)
    graph.add_edge("transform", "retrieve")
    graph.add_edge("retrieve", "rerank")
    graph.add_edge("rerank", "generate")
    graph.add_edge("generate", END)

    return graph.compile()


def graph_from_store(vector_store, llm: BaseChatModel, settings: Settings):
    """Build the full pipeline around an existing vector store."""
    retriever = make_retriever(vector_store, settings)
    parents = ParentExpander(Corpus(vector_store)) if settings.parent_context else None
    return build_graph(
        llm,
        retriever,
        query_transform=settings.query_transform,
        reranker=get_reranker(settings, llm),
        top_k=settings.top_k,
        parents=parents,
        prompt_version=settings.rag_prompt_version,
        # Only the LLM reranker's 0-10 scores have a meaning we can set a bar on.
        min_relevance=settings.min_relevance if settings.reranker == "llm" else None,
    )


def create_graph(settings: Settings):
    """Build the graph with the real components (OpenAI + the chosen vector DB)."""
    vector_store = get_vector_store(settings, get_embeddings(settings))
    return graph_from_store(vector_store, get_llm(settings), settings)
