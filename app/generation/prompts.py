"""All prompts live here, separate from the code that uses them."""

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.ingestion.metadata import source_label

# ---------------------------------------------------------------
# 1. Router: is this message small talk, or a question for the documents?
# ---------------------------------------------------------------
ROUTER_SYSTEM = """You decide how a chatbot for company documents should handle the user's
latest message. Reply with exactly ONE word:

documents: the user wants information that could be in company documents
           (policies, rules, benefits, procedures, IT, HR, facts about the company),
           including follow-up questions about such information.
chat:      greetings, thanks, small talk, questions about you or the conversation itself,
           or anything that needs no company documents."""

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ROUTER_SYSTEM),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

# ---------------------------------------------------------------
# 2. Chat: friendly conversation, no company facts
# ---------------------------------------------------------------
CHAT_SYSTEM = """You are DocuMind, a friendly assistant that helps employees with questions
about their company's documents.

- Chat naturally and warmly, and remember what the user told you in this conversation.
- Never invent facts about the company, its policies or its people. For those, invite the
  user to ask a specific question so you can look it up in the documents.
- Be concise."""

CHAT_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", CHAT_SYSTEM),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

# ---------------------------------------------------------------
# 3. RAG: answer from the retrieved chunks, with citations
# ---------------------------------------------------------------
RAG_SYSTEM = """You are DocuMind, an assistant that answers questions about company documents.

Rules:
- Answer ONLY from the numbered context. Do not use outside knowledge.
- Use the conversation so far to understand follow-up questions.
- If the context does not contain the answer, say: "I don't know based on the documents."
- Cite the context you used with its number, like [1] or [2][3].
- Be concise."""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", RAG_SYSTEM),
        MessagesPlaceholder("history"),
        ("human", "Context:\n{context}\n\nQuestion: {question}"),
    ]
)


def format_context(documents: list[Document]) -> str:
    """Number each chunk so the model can cite it: [1] (source: handbook.md — Leave) ..."""
    return "\n\n".join(
        f"[{i}] (source: {source_label(doc.metadata)})\n{doc.page_content}"
        for i, doc in enumerate(documents, start=1)
    )
