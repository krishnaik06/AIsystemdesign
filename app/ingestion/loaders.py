"""Step 1 of ingestion: read files into LangChain Documents (text + metadata).

Parsing quality decides answer quality: if a table comes out as a jumble of words,
no retriever or prompt can fix it later. So every loader here does two things:

1. Extract CLEAN text: no scripts, menus or footers, and tables kept as tables.
2. Keep the STRUCTURE as Markdown headings (# Title, ## Section). The structure-aware
   chunker (chunker.py) uses them to split by section and to label each chunk.

Every Document gets the same base metadata: `source` (file name) and `file_type`.
Some formats add more: `page` (PDF), `row` (CSV), `title` (DOCX, HTML).
"""

import csv
from collections.abc import Callable
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as open_docx
from docx.table import Table
from langchain_core.documents import Document
from pypdf import PdfReader


def clean(text: str) -> str:
    """Collapse runs of spaces, tabs and newlines (HTML is full of them) into single spaces."""
    return " ".join(text.split())


def base_metadata(path: Path) -> dict:
    return {"source": path.name, "file_type": path.suffix.lower().lstrip(".")}


def markdown_table(rows: list[list[str]]) -> str:
    """Rows of cells → a Markdown table. LLMs read this far better than loose words."""
    if not rows:
        return ""
    cells = [[clean(cell).replace("|", "/") for cell in row] for row in rows]
    header, *body = cells
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in body]
    return "\n".join(lines)


# ---------------------------------------------------------------
# One loader per file type. Each one: Path → list[Document]
# ---------------------------------------------------------------
def load_text(path: Path) -> list[Document]:
    """Markdown or plain text: the whole file as one Document."""
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata=base_metadata(path))]


def load_pdf(path: Path) -> list[Document]:
    """One Document per page, so answers can cite page numbers."""
    reader, meta = PdfReader(path), base_metadata(path)
    return [
        Document(page_content=page.extract_text() or "", metadata={**meta, "page": i})
        for i, page in enumerate(reader.pages)
    ]


def load_docx(path: Path) -> list[Document]:
    """Word: headings become # lines, tables become Markdown tables, in reading order."""
    doc = open_docx(path)
    parts = []
    for block in doc.iter_inner_content():  # paragraphs AND tables, in document order
        if isinstance(block, Table):
            parts.append(markdown_table([[c.text for c in row.cells] for row in block.rows]))
            continue
        text = block.text.strip()
        if not text:
            continue
        style = block.style.name if block.style is not None else ""
        if style == "Title":
            parts.append(f"# {text}")
        elif style.startswith("Heading ") and style[-1].isdigit():
            parts.append(f"{'#' * (int(style[-1]) + 1)} {text}")  # Heading 1 → ## (Title is #)
        elif style.startswith("List"):
            parts.append(f"- {text}")
        else:
            parts.append(text)

    metadata = {**base_metadata(path), "title": doc.core_properties.title or path.stem}
    return [Document(page_content="\n\n".join(parts), metadata=metadata)]


HTML_NOISE = ["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]
HTML_BLOCKS = ["h1", "h2", "h3", "h4", "p", "li", "table"]


def load_html(path: Path) -> list[Document]:
    """HTML: drop menus/scripts/footers, keep headings, paragraphs, lists and tables."""
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "html.parser")
    title = clean(soup.title.get_text()) if soup.title else path.stem
    for tag in soup(HTML_NOISE):
        tag.decompose()  # remove the element and everything inside it

    parts = []
    for el in (soup.body or soup).find_all(HTML_BLOCKS):
        if el.find_parent(["table", "li"]):
            continue  # already included as part of its table or list item
        if el.name == "table":
            rows = [[cell.get_text(" ") for cell in tr.find_all(["th", "td"])]
                    for tr in el.find_all("tr")]
            parts.append(markdown_table(rows))
        elif el.name.startswith("h"):
            parts.append(f"{'#' * int(el.name[1])} {clean(el.get_text(' '))}")
        elif text := clean(el.get_text(" ")):
            parts.append(f"- {text}" if el.name == "li" else text)

    metadata = {**base_metadata(path), "title": title}
    return [Document(page_content="\n\n".join(parts), metadata=metadata)]


def load_csv(path: Path) -> list[Document]:
    """A table: one Document per row, written as "column: value" lines.

    One row = one fact (one office, one product). Splitting a table by characters
    would cut rows in half and separate values from their column names.
    """
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    return [
        Document(
            page_content="\n".join(f"{col}: {val}" for col, val in row.items() if val),
            metadata={**base_metadata(path), "row": i},
        )
        for i, row in enumerate(rows, start=1)
    ]


# ---------------------------------------------------------------
# The registry: file extension → loader.
# Supporting a new format = write one function + add one line here.
# ---------------------------------------------------------------
LOADERS: dict[str, Callable[[Path], list[Document]]] = {
    ".md": load_text,
    ".txt": load_text,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".html": load_html,
    ".htm": load_html,
    ".csv": load_csv,
}
SUPPORTED = set(LOADERS)


def load_file(path: Path) -> list[Document]:
    """Load one supported file."""
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.name} (supported: {sorted(SUPPORTED)})")
    return loader(path)


def load_path(path: str | Path) -> list[Document]:
    """Load a single file, or every supported file inside a folder (including sub-folders)."""
    path = Path(path)
    if path.is_file():
        return load_file(path)
    if not path.is_dir():
        raise FileNotFoundError(f"No such file or folder: {path}")

    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
    return [doc for file in files for doc in load_file(file)]
