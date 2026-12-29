"""
Section 15: the answer cache, as two nodes around the graph (like the guards).

    START → guard_input → cache_lookup ─┬─ hit ──────────────────────────────────► END
                                        └─ miss ─► route → … → guard_output → cache_store → END

The lookup comes AFTER the input guard: a blocked question is never answered from the
cache. The store comes AFTER the output guard: only a checked, cleaned answer is kept.
"""

from langgraph.graph import END, StateGraph

from app.cache import AnswerCache
from app.graph.state import ChatState


def make_cache_lookup_node(cache: AnswerCache, namespace: str):
    def cache_lookup(state: ChatState) -> dict:
        hit = cache.lookup(state, namespace)
        if hit is None:
            return {"cache": {"hit": None}}
        how = "exact" if hit.kind == "exact" else f'semantic {hit.similarity:.2f}: "{hit.question}"'
        return {**hit.state, "cache": {"hit": hit.kind, "question": hit.question,
                                       "similarity": round(hit.similarity, 3)},
                "actions": [f"cache → hit ({how})"]}

    return cache_lookup


def make_cache_store_node(cache: AnswerCache, namespace: str):
    def cache_store(state: ChatState) -> dict:
        if cache.store(state, namespace):
            return {"actions": ["cache → stored"]}
        return {}

    return cache_store


def add_cache(graph: StateGraph, first: str, cache: AnswerCache | None,
              namespace: str = "") -> tuple[str, str]:
    """Add the two nodes. Returns (where the graph now starts, where answers now go):
    ("cache_lookup", "cache_store"), or (first, END) when there is no cache."""
    if cache is None:
        return first, END
    graph.add_node("cache_lookup", make_cache_lookup_node(cache, namespace))
    graph.add_conditional_edges(
        "cache_lookup", lambda state: END if (state.get("cache") or {}).get("hit") else first,
        [first, END])
    graph.add_node("cache_store", make_cache_store_node(cache, namespace))
    graph.add_edge("cache_store", END)
    return "cache_lookup", "cache_store"
