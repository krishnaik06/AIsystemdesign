"""
One function per step of the flow.

Each `make_*` function receives what the node needs (a retriever, an LLM)
and returns the node itself: a function `state → updates`. This keeps nodes
easy to test: pass in fakes, call the node, check what it returns.
"""

from langchain_core.language_models import BaseChatModel
from langchain_core.retrievers import BaseRetriever

from app.generation.generator import generate_answer
from app.graph.state import RAGState


def make_retrieve_node(retriever: BaseRetriever):
    def retrieve(state: RAGState) -> dict:
        """Find the chunks most relevant to the question."""
        return {"documents": retriever.invoke(state["question"])}

    return retrieve


def make_generate_node(llm: BaseChatModel):
    def generate(state: RAGState) -> dict:
        """Answer the question from the retrieved chunks."""
        return {"answer": generate_answer(llm, state["question"], state["documents"])}

    return generate
