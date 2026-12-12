"""
One function per step of the flow.

Each `make_*` function receives what the node needs (a retriever, an LLM)
and returns the node itself: a function `state → updates`. This keeps nodes
easy to test: pass in fakes, call the node, check what it returns.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.generation.generator import chat_reply, classify_question, generate_answer
from app.graph.state import ChatState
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


def make_retrieve_node(retriever: BaseRetriever):
    def retrieve(state: ChatState) -> dict:
        """Find the chunks most relevant to the question (only matching ones, if filtered)."""
        return {"documents": retrieve_chunks(retriever, state["question"], state.get("filters"))}

    return retrieve


def make_generate_node(llm: BaseChatModel):
    def generate(state: ChatState) -> dict:
        """Answer the question from the retrieved chunks."""
        answer = generate_answer(llm, state["question"], state["documents"], state.get("history"))
        return {"answer": answer}

    return generate


def pick_route(state: ChatState) -> str:
    """Used by the conditional edge after "route": returns the name of the next node."""
    return "chat" if state["route"] == "chat" else "retrieve"
