"""Step 2 of ingestion: split Documents into chunks, with a strategy you choose.

| Strategy    | How it cuts                                   | Good for                     |
|-------------|-----------------------------------------------|------------------------------|
| "fixed"     | every N characters, wherever that lands       | a baseline to compare with   |
| "recursive" | paragraphs → lines → words, until chunks fit  | plain text, PDFs             |
| "markdown"  | by heading first, then recursive inside each  | structured docs (the default)|
|             | section; labels chunks with their section     |                              |

Pick one with CHUNK_STRATEGY in .env. Compare them with scripts/compare_chunking.py.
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


def split_documents(
    docs: list[Document], chunk_size: int, chunk_overlap: int, strategy: str = "recursive"
) -> list[Document]:
    """Split with the chosen strategy.

    Each chunk keeps its parent's metadata (source, page...) plus `start_index`:
    where the chunk starts in the text it was cut from.
    """
    if strategy not in STRATEGIES:
        raise ValueError(f"Unknown chunk strategy {strategy!r} (choose from {sorted(STRATEGIES)})")
    return STRATEGIES[strategy](docs, chunk_size, chunk_overlap)
