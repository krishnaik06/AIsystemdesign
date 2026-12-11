from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.generation.prompts import RAG_PROMPT, format_context


def generate_answer(llm: BaseChatModel, question: str, documents: list[Document]) -> str:
    """Fill the prompt with the question and numbered context, then ask the LLM."""
    chain = RAG_PROMPT | llm | StrOutputParser()  # prompt → model → plain string
    return chain.invoke({"context": format_context(documents), "question": question})
