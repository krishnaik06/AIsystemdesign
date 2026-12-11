"""Step 1 of ingestion: read files into LangChain Documents (text + metadata)."""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader

SUPPORTED = {".pdf", ".md", ".txt"}


def load_pdf(path: Path) -> list[Document]:
    """One Document per page, so answers can cite page numbers."""
    reader = PdfReader(path)
    return [
        Document(page_content=page.extract_text() or "", metadata={"source": path.name, "page": i})
        for i, page in enumerate(reader.pages)
    ]


def load_text(path: Path) -> list[Document]:
    """The whole file as one Document."""
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata={"source": path.name})]


def load_file(path: Path) -> list[Document]:
    """Load one supported file."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".md", ".txt"}:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {path.name} (supported: {sorted(SUPPORTED)})")


def load_path(path: str | Path) -> list[Document]:
    """Load a single file, or every supported file inside a folder (including sub-folders)."""
    path = Path(path)
    if path.is_file():
        return load_file(path)
    if not path.is_dir():
        raise FileNotFoundError(f"No such file or folder: {path}")

    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
    return [doc for file in files for doc in load_file(file)]
