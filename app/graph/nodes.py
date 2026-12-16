"""
One function per step of the flow.

Each `make_*` function receives what the node needs (a retriever, an LLM)
and returns the node itself: a function `state → updates`. This keeps nodes
easy to test: pass in fakes, call the node, check what it returns.

Section 9 adds the agentic steps: grade, retry, web_search and database, and nodes
write a short line to "actions" (what happened), shown by the UI and the CLI.
"""

import sqlite3
from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.generation.citations import check_citations
from app.generation.generator import (
    NO_ANSWER,
    chat_reply,
    classify_question,
    generate_answer,
    grade_documents,
    retry_query,
    write_sql,
)
from app.generation.routing import why_hard, within_budget
from app.graph.state import ChatState
from app.retrieval.hybrid import reciprocal_rank_fusion
from app.retrieval.parents import ParentExpander
from app.retrieval.query_transform import standalone_question, transform_query
from app.retrieval.reranker import Reranker
from app.retrieval.retriever import retrieve as retrieve_chunks
from app.tools.database import SqlDatabase, UnsafeQuery
from app.tools.web import WebSearch, WebSearchError


def count(n: int, word: str) -> str:
    """count(1, "page") → "1 page" · count(4, "page") → "4 pages" (for the actions log)."""
    return f"{n} {word}" + ("" if n == 1 else "s")


def make_route_node(llm: BaseChatModel, available: set[str] | None = None):
    available = available or {"documents", "chat"}

    def route(state: ChatState) -> dict:
        """Decide where to look: documents, database, web, or nowhere (chat)."""
        chosen = classify_question(llm, state["question"], state.get("history"))
        if chosen not in available:  # e.g. "web" with WEB_SEARCH=off
            return {"route": "documents",
                    "actions": [f"route → documents ({chosen} is switched off)"]}
        if state.get("routes") is not None and chosen not in state["routes"]:
            # Section 11: e.g. the database belongs to another tenant
            return {"route": "documents",
                    "actions": [f"route → documents ({chosen} is not allowed for this user)"]}
        return {"route": chosen, "actions": [f"route → {chosen}"]}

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
        if len(queries) == 1:
            results = [retrieve_chunks(retriever, queries[0], filters)]
        else:  # Section 15: the searches at the same time, not one after another
            with ThreadPoolExecutor(max_workers=len(queries)) as pool:
                results = list(pool.map(lambda q: retrieve_chunks(retriever, q, filters),
                                        queries))
        if len(results) == 1:
            documents = results[0]
        else:
            longest = max(len(r) for r in results)  # keep as many as one search returns
            documents = reciprocal_rank_fusion(results)[:longest]
        searched = f'"{queries[0]}"' if len(queries) == 1 else f"{len(queries)} queries"
        return {"documents": documents, "attempts": state.get("attempts", 0) + 1,
                "actions": [f"search documents: {searched} → {count(len(documents), 'candidate')}"]}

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


def model_name(llm: BaseChatModel) -> str:
    return getattr(llm, "model_name", "") or getattr(llm, "model", "") or type(llm).__name__


def make_generate_node(llm: BaseChatModel, prompt_version: str = "latest",
                       min_relevance: float | None = None, *,
                       strong_llm: BaseChatModel | None = None, context_budget: int = 0):
    def generate(state: ChatState) -> dict:
        """Answer from the chunks as a RagAnswer, then check its citations.

        Weak context → "I don't know" WITHOUT calling the LLM: a model handed passages
        tends to answer from them even when they are off-topic.

        Section 15: the passages are cut to CONTEXT_TOKEN_BUDGET, and with model routing
        a hard question is answered by the strong model.
        """
        documents = state["documents"]
        if context_is_weak(documents, min_relevance):
            return {"answer": NO_ANSWER, "answerable": False, "citations": []}
        update, actions = {}, []
        kept = within_budget(documents, context_budget)
        if len(kept) < len(documents):
            update["documents"] = documents = kept  # the [n] in the answer = these passages
            actions.append(f"budget → {count(len(kept), 'passage')} fit in {context_budget} "
                           "tokens")
        chosen = llm
        if strong_llm is not None:
            reason = why_hard(state["question"], documents)
            chosen = strong_llm if reason else llm
            actions.append(f"model → {model_name(chosen)} ({reason or 'easy question'})")
        result = generate_answer(chosen, state["question"], documents, state.get("history"),
                                 prompt_version)
        return {**update, "answer": result.answer, "answerable": result.answerable,
                "citations": check_citations(result, documents), "model": model_name(chosen),
                **({"actions": actions} if actions else {})}

    return generate


# ---------------------------------------------------------------
# Section 9: corrective RAG
# ---------------------------------------------------------------
def make_grade_node(llm: BaseChatModel, min_relevance: float | None = None):
    def grade(state: ChatState) -> dict:
        """Keep only the passages that help answer the question.

        Too weak to bother (nothing found, or every reranker score below MIN_RELEVANCE)?
        Then nothing is relevant, and no LLM call is needed to say so.
        """
        documents = state["documents"]
        question = state.get("search_question") or state["question"]
        if context_is_weak(documents, min_relevance):
            relevant, reason = [], "nothing found, or nothing scored above MIN_RELEVANCE"
        else:
            grades = grade_documents(llm, question, documents)
            relevant, reason = grades.relevant, grades.reason
        kept = [documents[n - 1] for n in relevant]
        return {"documents": kept,
                "grade": {"relevant": len(kept), "total": len(documents), "reason": reason},
                "actions": [f"grade → {len(kept)} of {len(documents)} passages relevant"
                            + (f": {reason}" if reason else "")]}

    return grade


def make_pick_after_grade(max_retries: int, web_fallback: bool):
    def pick_after_grade(state: ChatState) -> str:
        """The corrective decision: answer, search again, or look elsewhere."""
        if state["documents"]:
            return "generate"  # something relevant: answer from it
        if state.get("attempts", 1) <= max_retries:
            return "retry"  # nothing relevant: try another query
        return "web_search" if web_fallback else "generate"  # generate → "I don't know"

    return pick_after_grade


def make_retry_node(llm: BaseChatModel):
    def retry(state: ChatState) -> dict:
        """Write a different search query; the edge goes back to retrieve."""
        question = state.get("search_question") or state["question"]
        tried = state.get("queries") or [question]
        query = retry_query(llm, question, tried)
        return {"queries": [query], "actions": [f'retry → new query "{query}"']}

    return retry


# ---------------------------------------------------------------
# Section 9: tools (app/tools/) as nodes
# ---------------------------------------------------------------
def make_web_node(web: WebSearch, llm: BaseChatModel, k: int = 4):
    def web_search(state: ChatState) -> dict:
        """Search the web. Its pages replace the documents as the passages to answer from."""
        query = state.get("search_question") or standalone_question(
            llm, state["question"], state.get("history"))
        try:
            pages = web.search(query, k)
        except WebSearchError as error:  # the answer becomes "I don't know", not a 500
            return {"documents": [], "actions": [f"search web: failed ({error})"]}
        return {"documents": pages,
                "actions": [f'search web ({web.name}): "{query}" → {count(len(pages), "page")}']}

    return web_search


def make_database_node(database: SqlDatabase, llm: BaseChatModel):
    def query_database(state: ChatState) -> dict:
        """Text-to-SQL: write a SELECT, run it read-only. One repair if it fails."""
        question = standalone_question(llm, state["question"], state.get("history"))
        schema, feedback, actions, sql = database.schema(), "", [], ""
        for _ in range(2):  # the first try, then one repair with the error message
            sql = write_sql(llm, question, schema, feedback)
            if sql.upper() == "NONE":
                return {"documents": [], "sql": "",
                        "actions": [*actions, "query database: it can't answer this"]}
            try:
                result = database.run(sql)
            except (UnsafeQuery, sqlite3.Error) as error:
                feedback = f"\nYour previous query failed.\nQuery: {sql}\nError: {error}"
                actions.append(f"query database: failed ({error}), fixing the query")
                continue
            return {"documents": [database.document(sql, result)], "sql": sql,
                    "actions": [*actions, f"query database → {count(len(result.rows), 'row')}"]}
        actions[-1] = actions[-1].replace("fixing the query", "giving up")
        return {"documents": [], "sql": sql, "actions": actions}

    return query_database
