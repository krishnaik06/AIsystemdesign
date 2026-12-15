"""Step 2 of ingestion: split Documents into chunks, with a strategy you choose.

| Strategy    | How it cuts                                   | Good for                     |
|-------------|-----------------------------------------------|------------------------------|
| "fixed"     | every N characters, wherever that lands       | a baseline to compare with   |
| "recursive" | paragraphs → lines → words, until chunks fit  | plain text, PDFs             |
| "markdown"  | by heading first, then recursive inside each  | structured docs (the default)|
|             | section; labels chunks with their section     |                              |

Pick one with CHUNK_STRATEGY in .env. Compare them with scripts/compare_chunking.py.

Section 10: tables and image descriptions are NOT cut by the strategy. An image's
description stays whole, and a table is only split when it is too long, between rows,
with its caption and header row repeated in every piece: a row without its column names
is just a list of numbers.
"""

from collections.abc import Callable

from langchain_core.documents import Document
from langchain_text_splitters import (
    CharacterTextSplitter,
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

HEADINGS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


def split_fixed(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Cut every `chunk_size` characters. Simple, but it cuts words and sentences in half."""
    splitter = CharacterTextSplitter(
        separator="", chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    return splitter.split_documents(docs)


def split_recursive(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split on paragraphs first, then lines, then words, so chunks stay readable."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=chunk_overlap, add_start_index=True
    )
    return splitter.split_documents(docs)


def split_markdown(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Structure-aware: one piece per section, then recursive splitting of long sections.

    Each chunk gets a `section` label such as "Leave > Annual leave", built from the
    headings above it. That label helps retrieval and gives users precise citations.
    """
    by_heading = MarkdownHeaderTextSplitter(HEADINGS, strip_headers=False)
    sections = []
    for doc in docs:
        for piece in by_heading.split_text(doc.page_content):
            headings = [piece.metadata[key] for _, key in HEADINGS if key in piece.metadata]
            if len(headings) > 1:
                headings = headings[1:]  # drop the document title: "Leave > Paid leave" is enough
            metadata = {**doc.metadata}  # keep source, page, row, title...
            if headings:
                metadata["section"] = " > ".join(headings)
            sections.append(Document(page_content=piece.page_content, metadata=metadata))
    return split_recursive(sections, chunk_size, chunk_overlap)


STRATEGIES: dict[str, Callable[[list[Document], int, int], list[Document]]] = {
    "fixed": split_fixed,
    "recursive": split_recursive,
    "markdown": split_markdown,
}


def split_table(doc: Document, chunk_size: int) -> list[Document]:
    """Section 10: a long Markdown table → pieces of whole rows, each with the header again."""
    if len(doc.page_content) <= chunk_size:
        return [Document(page_content=doc.page_content,
                         metadata={**doc.metadata, "start_index": 0})]
    lines = doc.page_content.split("\n")
    first = next(i for i, line in enumerate(lines) if line.startswith("|"))
    head = "\n".join(lines[:first + 2])  # caption, blank line, header row, |---| line
    pieces, rows = [], []
    for line in lines[first + 2:]:
        if rows and len(head) + sum(len(r) + 1 for r in rows) + len(line) > chunk_size:
            pieces.append(rows)
            rows = []
        rows.append(line)
    pieces.append(rows)
    start, chunks = first + 2, []
    for rows in pieces:
        text = head + "\n" + "\n".join(rows)
        chunks.append(Document(page_content=text, metadata={**doc.metadata, "start_index": start}))
        start += len(rows)  # here: the row the piece starts at (keeps chunk ids unique)
    return chunks


def split_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int, strategy: str = "recursive"
) -> list[Document]:
    """Split with the chosen strategy.

    Each chunk keeps its parent's metadata (source, page...) plus `start_index`:
    where the chunk starts in the text it was cut from.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunk strategy {strategy!r} (choose from {sorted(STRATEGIES)})")
    text = [d for d in docs if d.metadata.get("content_type", "text") == "text"]
    chunks = STRATEGIES[strategy](text, chunk_size, chunk_overlap)
    for doc in docs:  # Section 10: tables and images keep their own shape
        if doc.metadata.get("content_type") == "table":
            chunks += split_table(doc, chunk_size)
        elif doc.metadata.get("content_type") == "image":
            chunks.append(Document(page_content=doc.page_content,
                                   metadata={**doc.metadata, "start_index": 0}))
    return chunks
