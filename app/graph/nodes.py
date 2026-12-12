"""
One function per step of the flow.

Each `make_*` function receives what the node needs (a retriever, an LLM)
and returns the node itself: a function `state → updates`. This keeps nodes
easy to test: pass in fakes, call the node, check what it returns.
"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.generation.citations import check_citations
from app.generation.generator import NO_ANSWER, chat_reply, classify_question, generate_answer
from app.graph.state import ChatState
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.parents import ParentExpander
from app.retrieval.query_transform import transform_query
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import retrieve as retrieve_chunks


def make_route_node(llm: BaseChatModel):
    def route(state: ChatState) -> dict:
        """Decide: answer directly ("chat") or search the documents ("documents")?"""
        return {"route": classify_question(llm, state["question"], state.get("history"))}

    return route


def make_chat_node(llm: BaseChatModel):
    def chat(state: ChatState) -> dict:
        """Reply conversationally. No documents needed."""
        return {"answer": chat_reply(llm, state["question"], state.get("history")), "documents": []}

    return chat


def make_transform_node(llm: BaseChatModel, mode: str = "none"):
    def transform(state: ChatState) -> dict:
        """Turn the question into better search queries (see retrieval/query_transform.py)."""
        standalone, queries = transform_query(llm, state["question"], state.get("history"), mode)
        return {"search_question": standalone, "queries": queries}

    return transform


def make_retrieve_node(retriever: BaseRetriever):
    def retrieve(state: ChatState) -> dict:
        """Search with every query (only matching chunks, if filtered); merge with RRF."""
        queries = state.get("queries") or [state["question"]]
        filters = state.get("filters")
        results = [retrieve_chunks(retriever, q, filters) for q in queries]
        if len(results) == 1:
            return {"documents": results[0]}
        longest = max(len(r) for r in results)  # keep as many as one search returns
        return {"documents": reciprocal_rank_fusion(results)[:longest]}

    return retrieve


def make_rerank_node(reranker: Reranker | None = None, top_k: int | None = None,
                     parents: ParentExpander | None = None):
    def rerank(state: ChatState) -> dict:
        """Keep the best top_k candidates (reranked, if a reranker is set); expand to parents."""
        documents = state["documents"]
        question = state.get("search_question") or state["question"]
        if reranker is not None and top_k is not None:
            documents = reranker.rerank(question, documents, top_k)
        elif top_k is not None:
            documents = documents[:top_k]
        if parents is not None:
            documents = parents.expand(documents)
        return {"documents": documents}

    return rerank


def context_is_weak(documents: list[Document], min_relevance: float | None) -> bool:
    """True when nothing was found, or when even the best chunk scored below min_relevance."""
    if not documents:
        return True
    scores = [d.metadata.get("rerank_score") for d in documents]
    if min_relevance is None or None in scores:
        return False  # no scores to judge by: let the LLM decide
    return max(scores) < min_relevance


def make_generate_node(llm: BaseChatModel, prompt_version: str = "latest",
                       min_relevance: float | None = None):
    def generate(state: ChatState) -> dict:
        """Answer from the chunks as a RagAnswer, then check its citations.

        Weak context → "I don't know" WITHOUT calling the LLM: a model handed passages
        tends to answer from them even when they are off-topic.
        """
        documents = state["documents"]
        if context_is_weak(documents, min_relevance):
            return {"answer": NO_ANSWER, "answerable": False, "citations": []}
        result = generate_answer(llm, state["question"], documents, state.get("history"),
                                 prompt_version)
        return {"answer": result.answer, "answerable": result.answerable,
                "citations": check_citations(result, documents)}

    return generate


def pick_route(state: ChatState) -> str:
    """Used by the conditional edge after "route": returns the name of the next node."""
    return "chat" if state["route"] == "chat" else "transform"
