"""
Contextual chunks: give every chunk a short "where am I?" line BEFORE it is embedded.

A chunk like "Up to 5 unused days can be carried over" doesn't say WHAT can be carried
over. Prefixing its context makes both vector and keyword search find it:

    Northwind Labs: Employee Handbook › Leave Policy > Paid Leave
    Up to 5 unused days can be carried over to the next year...

| CONTEXTUAL_CHUNKS | Context line                               | Cost                   |
|-------------------|--------------------------------------------|------------------------|
| off               | none                                       | free                   |
| headers           | document title + section, from metadata    | free                   |
| llm               | one sentence written by the LLM, reading   | one LLM call per chunk |
|                   | the whole document ("contextual retrieval")|                        |

The added line is also saved in metadata["context"], so it can be removed again later
(parents.py does this when it joins chunks back together).
"""

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser

from app.generation.prompts import CONTEXT_PROMPT

DOCUMENT_CHARS = 6000  # how much of the document the LLM reads per chunk (keeps cost down)


def with_context(chunk: Document, context: str) -> Document:
    prefix = f"{context.strip()}\n\n"
    return Document(page_content=prefix + chunk.page_content,
                    metadata={**chunk.metadata, "context": prefix})


def header_context(chunk: Document) -> str:
    meta = chunk.metadata
    title = meta.get("title") or meta.get("source", "")
    return " › ".join(str(part) for part in (title, meta.get("section")) if part)


def add_headers(chunks: list[Document]) -> list[Document]:
    return [with_context(c, header_context(c)) for c in chunks]


def add_llm_context(chunks: list[Document], documents: list[Document],
                    llm: BaseChatModel) -> list[Document]:
    """For each chunk, the LLM reads its whole document and writes one situating sentence."""
    full_text: dict[str, str] = {}
    for doc in documents:  # a PDF or CSV loads as many documents: join them per file
        source = doc.metadata.get("source", "")
        full_text[source] = full_text.get(source, "") + doc.page_content + "\n"
    chain = CONTEXT_PROMPT | llm | StrOutputParser()
    return [
        with_context(chunk, chain.invoke({
            "document": full_text.get(chunk.metadata.get("source", ""), "")[:DOCUMENT_CHARS],
            "chunk": chunk.page_content,
        }))
        for chunk in chunks
    ]
