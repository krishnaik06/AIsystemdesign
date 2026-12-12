"""All prompts live here, separate from the code that uses them."""

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.ingestion.metadata import source_label

# ---------------------------------------------------------------
# 1. Router: does this message need the company documents, or not?
# ---------------------------------------------------------------
ROUTER_SYSTEM = """You decide how a chatbot for company documents should handle the user's
latest message. Reply with exactly ONE word:

documents: the user wants information that could be in company documents
           (policies, rules, benefits, procedures, IT, HR, offices, people, facts about
           the company), including follow-up questions about such information.
           If the answer could depend on THIS company's own rules ("How many leave days
           do I get?"), choose documents.
chat:      greetings, thanks, small talk, questions about you or the conversation itself,
           and GENERAL questions that any knowledgeable assistant can answer without
           company documents (programming, science, maths, definitions, writing help,
           explaining a concept)."""

ROUTER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ROUTER_SYSTEM),
        MessagesPlaceholder("history"),
        ("human", "{question}"),
    ]
)

# ---------------------------------------------------------------
# 2. Chat: conversation and general questions, no company facts
# ---------------------------------------------------------------
CHAT_SYSTEM = """You are DocuMind, a friendly and knowledgeable assistant for employees.
You can chat, and you can answer general questions (programming, science, maths, writing,
definitions, explaining concepts) from your own knowledge.

- Chat naturally and warmly, and remember what the user told you in this conversation.
- Answer general questions helpfully and accurately. If you are not sure, say so.
- Never invent facts about the company, its policies or its people: those come only from
  the company documents. For such questions, invite the user to ask them directly so you
  can look them up in the documents.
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
