"""Step 1 of ingestion: read files into LangChain Documents (text + metadata).

Parsing quality decides answer quality: if a table comes out as a jumble of words,
no retriever or prompt can fix it later. So every loader here does two things:

1. Extract CLEAN text: no scripts, menus or footers, and tables kept as tables.
2. Keep the STRUCTURE as Markdown headings (# Title, ## Section). The structure-aware
   chunker (chunker.py) uses them to split by section and to label each chunk.

Every Document gets the same base metadata: `source` (file name), `file_type` and
`content_type`. Some formats add more: `page` (PDF), `row` (CSV), `title` (DOCX, HTML).

Section 10 makes ingestion multi-modal. A PDF page is no longer one block of text:

    page text   → content_type "text"
    each table  → content_type "table"  a Markdown table with its caption ("Table 1")
    each image  → content_type "image"  a vision model's description of it ("Figure 1")

All three are embedded and searched the same way: an image is found through the WORDS
that describe it. Image files (.png, .jpg) are read the same way as a picture in a PDF.
"""

import csv
import io
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import pdfplumber
from bs4 import BeautifulSoup
from docx import Document as open_docx
from docx.table import Table
from langchain_core.documents import Document
from PIL import Image
from pypdf import PdfReader

# (image bytes, MIME type, what is around it) → a description, or "" to skip the image
Describer = Callable[[bytes, str, str], str]


@dataclass(frozen=True)
class LoadOptions:
    """Section 10: how to read PDFs and images (built from the settings in pipeline.py)."""

    pdf_parser: str = "layout"  # "text": plain text (Section 2) · "layout": tables found too
    describe: Describer | None = None  # None: images are skipped
    image_dir: Path | None = None  # where extracted images are saved, for the UI to show


DEFAULT = LoadOptions()
MIN_IMAGE_SIDE = 100  # pixels: smaller images are icons and logos, not worth a description
MAX_IMAGE_SIDE = 1024  # bigger images are shrunk first: fewer tokens, same answer


def clean(text: str) -> str:
    """Collapse runs of spaces, tabs and newlines (HTML is full of them) into single spaces."""
    return " ".join(text.split())


def base_metadata(path: Path) -> dict:
    return {"source": path.name, "file_type": path.suffix.lower().lstrip("."),
            "content_type": "text"}  # Section 10: or "table", "image"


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
# One loader per file type. Each one: (Path, LoadOptions) → list[Document]
# Only the PDF and image loaders use the options.
# ---------------------------------------------------------------
def load_text(path: Path, options: LoadOptions = DEFAULT) -> list[Document]:
    """Markdown or plain text: the whole file as one Document."""
    return [Document(page_content=path.read_text(encoding="utf-8"), metadata=base_metadata(path))]


def load_pdf(path: Path, options: LoadOptions = DEFAULT) -> list[Document]:
    """Text per page (page numbers for citations), then tables and images (Section 10)."""
    reader, meta = PdfReader(path), base_metadata(path)
    if options.pdf_parser == "layout":
        documents = pdf_pages_and_tables(path, meta)
    else:  # "text": Section 2's loader. Tables come out as loose words
        documents = [Document(page_content=page.extract_text() or "", metadata={**meta, "page": i})
                     for i, page in enumerate(reader.pages)]
    if options.describe is not None:
        documents += pdf_images(reader, path, meta, documents, options)
    return documents


# ---------------------------------------------------------------
# Section 10: tables and images in PDFs
# ---------------------------------------------------------------
def caption_above(page, top: float) -> str:
    """The line just above a table: usually its caption ("Table 1: Revenue by region")."""
    if top < 2:
        return ""
    lines = (page.crop((0, max(0, top - 30), page.width, top)).extract_text() or "").splitlines()
    return lines[-1].strip() if lines else ""


def pdf_pages_and_tables(path: Path, meta: dict) -> list[Document]:
    """pdfplumber reads where every character is, so it can find tables by their layout.

    Each table becomes a Markdown table in its OWN Document (content_type "table"),
    and the page text is read WITHOUT the table's characters, so nothing appears twice.
    """
    pages, tables = [], []
    with pdfplumber.open(path) as pdf:
        for i, page in enumerate(pdf.pages):
            found = page.find_tables()
            boxes = [table.bbox for table in found]

            def outside_tables(obj, boxes=boxes) -> bool:
                if obj.get("object_type") != "char":
                    return True
                x, y = (obj["x0"] + obj["x1"]) / 2, (obj["top"] + obj["bottom"]) / 2
                return not any(x0 <= x <= x1 and top <= y <= bottom
                               for x0, top, x1, bottom in boxes)

            text = page.filter(outside_tables).extract_text() or ""
            pages.append(Document(page_content=text, metadata={**meta, "page": i}))
            for table in found:
                rows = [[cell or "" for cell in row] for row in table.extract()]
                if len(rows) < 2:
                    continue  # a single line in a box is not a table
                number = len(tables) + 1
                caption = caption_above(page, table.bbox[1])
                if not caption.lower().startswith("table"):
                    caption = f"Table {number}" + (f": {caption}" if caption else "")
                tables.append(Document(
                    page_content=f"{caption}\n\n{markdown_table(rows)}",
                    metadata={**meta, "page": i, "content_type": "table", "table": number}))
    return pages + tables


def image_bytes(image: Image.Image) -> bytes:
    """Any image → a PNG at most MAX_IMAGE_SIDE pixels wide or high."""
    image = image.convert("RGBA" if "A" in image.getbands() else "RGB")
    image.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))  # keeps the proportions
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_document(image: Image.Image, name: str, meta: dict, context: str,
                   options: LoadOptions) -> Document | None:
    """Describe one image, save it for the UI, and return its Document (None: skipped)."""
    if min(image.size) < MIN_IMAGE_SIDE or options.describe is None:
        return None
    png = image_bytes(image)
    description = options.describe(png, "image/png", context).strip()
    if not description:
        return None  # the model said it is decorative: a logo, a divider
    if options.image_dir is not None:
        options.image_dir.mkdir(parents=True, exist_ok=True)
        (options.image_dir / name).write_bytes(png)
    return Document(page_content=description,
                    metadata={**meta, "content_type": "image", "image": name})


def pdf_images(reader: PdfReader, path: Path, meta: dict, pages: list[Document],
               options: LoadOptions) -> list[Document]:
    """Every picture in the PDF, described in words by a vision model ("Figure 1", ...)."""
    text_of = {d.metadata["page"]: d.page_content for d in pages
               if d.metadata.get("content_type") == "text"}
    documents = []
    for i, page in enumerate(reader.pages):
        for picture in page.images:
            number = len(documents) + 1
            context = f"{path.name}, page {i + 1}. The page says:\n{text_of.get(i, '')[:1500]}"
            document = image_document(picture.image, f"{path.stem}-p{i + 1}-{number}.png",
                                      {**meta, "page": i, "figure": number}, context, options)
            if document is not None:
                document.page_content = f"Figure {number} (page {i + 1}): " \
                                        f"{document.page_content}"
                documents.append(document)
    return documents


def load_image(path: Path, options: LoadOptions = DEFAULT) -> list[Document]:
    """A picture on its own (.png, .jpg): its description is the document."""
    with Image.open(path) as image:
        document = image_document(image, f"{path.stem}.png", base_metadata(path),
                                  f"An image file named {path.name}.", options)
    return [document] if document is not None else []


def load_docx(path: Path, options: LoadOptions = DEFAULT) -> list[Document]:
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


def load_html(path: Path, options: LoadOptions = DEFAULT) -> list[Document]:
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


def load_csv(path: Path, options: LoadOptions = DEFAULT) -> list[Document]:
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
LOADERS: dict[str, Callable[[Path, LoadOptions], list[Document]]] = {
    ".md": load_text,
    ".txt": load_text,
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".html": load_html,
    ".htm": load_html,
    ".csv": load_csv,
    ".png": load_image,  # Section 10: images, described by a vision model
    ".jpg": load_image,
    ".jpeg": load_image,
}
SUPPORTED = set(LOADERS)


def load_file(path: Path, options: LoadOptions = DEFAULT) -> list[Document]:
    """Load one supported file."""
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise ValueError(f"Unsupported file type: {path.name} (supported: {sorted(SUPPORTED)})")
    return loader(path, options)


def load_path(path: str | Path, options: LoadOptions = DEFAULT) -> list[Document]:
    """Load a single file, or every supported file inside a folder (including sub-folders)."""
    path = Path(path)
    if path.is_file():
        return load_file(path, options)
    if not path.is_dir():
        raise FileNotFoundError(f"No such file or folder: {path}")

    files = sorted(p for p in path.rglob("*") if p.suffix.lower() in SUPPORTED)
    return [doc for file in files for doc in load_file(file, options)]
