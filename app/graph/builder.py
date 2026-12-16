import hashlib
import json

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever
from langgraph.graph import StateGraph

from app.cache import AnswerCache
from app.config import Settings
from app.graph.agent import build_agent_graph
from app.graph.cache import add_cache
from app.graph.guards import add_guards
from app.graph.nodes import (
    make_chat_node,
    make_database_node,
    make_generate_node,
    make_grade_node,
    make_pick_after_grade,
    make_rerank_node,
    make_retrieve_node,
    make_retry_node,
    make_route_node,
    make_transform_node,
    make_web_node,
)
from app.graph.state import ChatState
from app.guardrails import InputGuard, OutputGuard
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm
from app.providers.vectorstore import get_vector_store
from app.retrieval.corpus import Corpus
from app.retrieval.parents import ParentExpander
from app.retrieval.reranker import Reranker, get_reranker
from app.retrieval.retriever import make_retriever
from app.tools.agent import make_tools
from app.tools.database import SqlDatabase
from app.tools.web import WebSearch, get_web_search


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
    grade: bool = False,
    max_retries: int = 1,
    web: WebSearch | None = None,
    web_results: int = 4,
    database: SqlDatabase | None = None,
    input_guard: InputGuard | None = None,
    output_guard: OutputGuard | None = None,
    cache: AnswerCache | None = None,
    cache_namespace: str = "",
    strong_llm: BaseChatModel | None = None,
    context_budget: int = 0,
):
    """Wire the nodes into a graph. Section 9's workflow, with everything switched on:

    START → route ─┬─ chat ──────► chat ─────────────────────────────────────────► END
                   ├─ database ──► database ───────────────────────────► generate ► END
                   ├─ web ───────► web_search ─────────────────────────► generate
                   └─ documents ─► transform → retrieve → rerank → grade ┬► generate
                                                  ▲                      ├► retry ─┐
                                                  └──────────────────────┼─────────┘
                                                                         └► web_search

    Each part is added only when it is switched on: no web → no web route and no
    fallback; no database → no database route; grade=False → rerank → generate
    (Section 8's graph exactly). The router's choice of a route that is off becomes
    "documents" (make_route_node).

    Section 15: with a cache, START → guard_input → cache_lookup (a hit ends there) and
    guard_output → cache_store → END. The generate node may pick the strong model.
    """
    graph = StateGraph(ChatState)
    # route name → the node it starts at
    routes = {"chat": "chat", "documents": "transform"}

    graph.add_node("chat", make_chat_node(llm))
    graph.add_node("transform", make_transform_node(llm, query_transform))
    graph.add_node("retrieve", make_retrieve_node(retriever))
    graph.add_node("rerank", make_rerank_node(reranker, top_k, parents))
    graph.add_node("generate", make_generate_node(llm, prompt_version, min_relevance,
                                                  strong_llm=strong_llm,
                                                  context_budget=context_budget))
    if web is not None:
        graph.add_node("web_search", make_web_node(web, llm, web_results))
        graph.add_edge("web_search", "generate")
        routes["web"] = "web_search"
    if database is not None:
        graph.add_node("database", make_database_node(database, llm))
        graph.add_edge("database", "generate")
        routes["database"] = "database"
    graph.add_node("route", make_route_node(llm, set(routes)))

    # Section 15: the cache sits between the guards and the rest (a hit skips it all).
    first, last = add_cache(graph, "route", cache, cache_namespace)
    # Section 14: START → guard_input → route, and the answer → guard_output → END.
    end = add_guards(graph, first, input_guard, output_guard, last)
    # A conditional edge: the function returns the name of the next node.
    graph.add_conditional_edges("route", lambda state: routes[state["route"]],
                                list(routes.values()))
    graph.add_edge("chat", end)
    graph.add_edge("transform", "retrieve")
    graph.add_edge("retrieve", "rerank")
    if grade:  # corrective RAG: check the passages before answering
        graph.add_node("grade", make_grade_node(llm, min_relevance))
        graph.add_node("retry", make_retry_node(llm))
        graph.add_edge("rerank", "grade")
        after_grade = ["generate", "retry"] + (["web_search"] if web is not None else [])
        graph.add_conditional_edges("grade", make_pick_after_grade(max_retries, web is not None),
                                    after_grade)
        graph.add_edge("retry", "retrieve")  # a loop: LangGraph allows cycles
    else:
        graph.add_edge("rerank", "generate")
    graph.add_edge("generate", end)

    return graph.compile()


# The settings that change an answer: two graphs share cached answers only if all match.
ANSWER_SETTINGS = ("llm_model", "embedding_model", "retrieval_mode", "top_k", "fetch_k",
                   "reranker", "query_transform", "parent_context", "rag_prompt_version",
                   "min_relevance", "orchestration", "grade_documents", "model_routing",
                   "strong_model", "context_token_budget", "max_answer_tokens", "redact",
                   "grounding_check", "output_guard", "nemo_output_check", "default_tenant")


def cache_namespace(settings: Settings) -> str:
    values = {name: getattr(settings, name) for name in ANSWER_SETTINGS}
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=str).encode()).hexdigest()[:16]


def get_cache(settings: Settings, vector_store=None) -> AnswerCache | None:
    """CACHE → the answer cache (semantic: with the vector store's embedding model)."""
    if settings.cache == "off":
        return None
    embeddings = None
    if settings.cache == "semantic":
        embeddings = getattr(vector_store, "embeddings", None) or get_embeddings(settings)
    return AnswerCache.from_settings(settings, embeddings)


def performance(settings: Settings, cache: AnswerCache | None) -> dict:
    """Section 15: the cache, model routing and the token budget, as build_graph() takes them."""
    strong = (get_llm(settings, settings.strong_model)
              if settings.model_routing == "rules" else None)
    return {"cache": cache, "cache_namespace": cache_namespace(settings), "strong_llm": strong,
            "context_budget": settings.context_token_budget}


def graph_from_store(vector_store, llm: BaseChatModel, settings: Settings,
                     cache: AnswerCache | None = None):
    """Build the full pipeline around an existing vector store: the workflow or the agent.
    `cache`: one shared by several graphs (the API's per-request options); None = from
    the settings."""
    retriever = make_retriever(vector_store, settings)
    parents = ParentExpander(Corpus(vector_store)) if settings.parent_context else None
    reranker = get_reranker(settings, llm)
    web = get_web_search(settings)  # None when WEB_SEARCH=off
    database = SqlDatabase.from_settings(settings)  # None when SQL_DATABASE is empty
    # Only the LLM reranker's 0-10 scores have a meaning we can set a bar on.
    min_relevance = settings.min_relevance if settings.reranker == "llm" else None
    guards = make_guards(settings, llm)  # Section 14
    if cache is None:
        cache = get_cache(settings, vector_store)
    perf = performance(settings, cache)  # Section 15

    if settings.orchestration == "agent":
        def tools(filters):
            return make_tools(retriever, reranker=reranker, top_k=settings.top_k,
                              parents=parents, web=web, web_results=settings.web_results,
                              database=database, filters=filters)

        return build_agent_graph(llm, tools, max_steps=settings.agent_max_steps,
                                 prompt_version=settings.rag_prompt_version, **guards, **perf)

    return build_graph(
        llm,
        retriever,
        query_transform=settings.query_transform,
        reranker=reranker,
        top_k=settings.top_k,
        parents=parents,
        prompt_version=settings.rag_prompt_version,
        min_relevance=min_relevance,
        grade=settings.grade_documents,
        max_retries=settings.max_retries,
        web=web,
        web_results=settings.web_results,
        database=database,
        **guards,
        **perf,
    )


def make_guards(settings: Settings, llm: BaseChatModel) -> dict:
    """Section 14: INPUT_GUARD and OUTPUT_GUARD → the guards build_graph() takes."""
    input_guard = None if settings.input_guard == "off" else InputGuard(settings.input_guard, llm)
    output_guard = OutputGuard.from_settings(settings) if settings.output_guard else None
    if settings.input_guard == "nemo" or settings.nemo_output_check:
        # Section 14b: NeMo Guardrails (uv sync --extra nemo). One NeMo app for both sides
        from app.guardrails.nemo_guard import NemoInputGuard, NemoOutputGuard, NemoRails

        nemo = NemoRails.from_settings(settings)
        if settings.input_guard == "nemo":
            input_guard = NemoInputGuard(nemo)
        if settings.nemo_output_check:
            output_guard = NemoOutputGuard(nemo, output_guard)
    return {"input_guard": input_guard, "output_guard": output_guard}


def create_graph(settings: Settings):
    """Build the graph with the real components (OpenAI + the chosen vector DB)."""
    vector_store = get_vector_store(settings, get_embeddings(settings))
    return graph_from_store(vector_store, get_llm(settings), settings)
