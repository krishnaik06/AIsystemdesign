"""All prompts live here, separate from the code that uses them."""

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate

SYSTEM_PROMPT = """You are DocuMind, an assistant that answers questions about company documents.

Rules:
- Answer ONLY from the numbered context. Do not use outside knowledge.
- If the context does not contain the answer, say: "I don't know based on the documents."
- Cite the context you used with its number, like [1] or [2][3].
- Be concise."""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def format_context(documents: list[Document]) -> str:
    """Number each chunk so the model can cite it: [1] (source: handbook.md) ..."""
    return "\n\n".join(
        f"[{i}] (source: {doc.metadata.get('source', 'unknown')})\n{doc.page_content}"
        for i, doc in enumerate(documents, start=1)
    )
