"""Step 2 of ingestion: split Documents into small, overlapping chunks."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def split_documents(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Document]:
    """Split on paragraphs first, then lines, then words, so chunks stay readable.

    Each chunk keeps its parent's metadata (source, page) plus `start_index`:
    where the chunk starts in the original text.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
    )
    return splitter.split_documents(docs)
