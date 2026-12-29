"""Section 2: loaders for every format, chunking strategies and metadata. All OFFLINE."""

import pytest
from docx import Document as WordDocument
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.config import ROOT, Settings
from app.generation.prompts import format_context
from app.ingestion.chunker import STRATEGIES, split_documents
from app.ingestion.loaders import SUPPORTED, load_csv, load_docx, load_file, load_html
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import chunk_id, chunk_path, ingest
from app.providers.vectorstore import get_vector_store
from scripts.compare_chunking import chunk_stats, evaluate

SAMPLE = ROOT / "data" / "sample"


# ---------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------
def test_docx_keeps_headings_lists_and_tables(tmp_path):
    path = tmp_path / "policy.docx"
    doc = WordDocument()
    doc.core_properties.title = "Travel Policy"
    doc.add_heading("Hotels", level=1)
    doc.add_paragraph("Caps per night.")
    table = doc.add_table(rows=2, cols=2)
    for r, row in enumerate([("City", "Cap"), ("London", "280")]):
        for c, value in enumerate(row):
            table.cell(r, c).text = value
    doc.add_paragraph("Minibar items", style="List Bullet")
    doc.save(path)

    [loaded] = load_docx(path)

    text = loaded.page_content
    assert "## Hotels" in text
    assert "| City | Cap |\n| --- | --- |\n| London | 280 |" in text
    assert "- Minibar items" in text
    assert text.index("Caps per night.") < text.index("| London |")  # reading order kept
    assert loaded.metadata == {"source": "policy.docx", "file_type": "docx", "content_type": "text",
                               "title": "Travel Policy"}


def test_html_drops_menus_and_scripts(tmp_path):
    path = tmp_path / "faq.html"
    path.write_text(
        "<html><head><title>FAQ</title><script>track()</script></head><body>"
        "<nav><a>Home</a></nav><h2>Pension</h2><p>We match   up to\n 5%.</p>"
        "<ul><li><p>Gym: 50 USD</p></li></ul><footer>© 2026</footer></body></html>",
        encoding="utf-8",
    )

    [loaded] = load_html(path)

    assert loaded.page_content == "## Pension\n\nWe match up to 5%.\n\n- Gym: 50 USD"
    assert loaded.metadata["title"] == "FAQ"


def test_csv_gives_one_document_per_row(tmp_path):
    path = tmp_path / "offices.csv"
    path.write_text("office,manager\nBerlin,Anna\nLondon,James\n", encoding="utf-8")

    rows = load_csv(path)

    assert [d.page_content for d in rows] == ["office: Berlin\nmanager: Anna",
                                              "office: London\nmanager: James"]
    assert rows[1].metadata == {"source": "offices.csv", "file_type": "csv",
                                "content_type": "text", "row": 2}


def test_unsupported_file_type_fails_loudly(tmp_path):
    path = tmp_path / "slides.pptx"
    path.write_bytes(b"PK")
    with pytest.raises(ValueError, match="Unsupported file type"):
        load_file(path)


def test_every_supported_format_is_in_the_sample_folder():
    suffixes = {p.suffix for p in SAMPLE.iterdir()}
    assert {".md", ".docx", ".html", ".csv", ".pdf"} <= suffixes <= SUPPORTED


# ---------------------------------------------------------------
# Chunking strategies
# ---------------------------------------------------------------
MARKDOWN = Document(
    "# Handbook\n\nIntro.\n\n## Leave\n\nYou get 24 days.\n\n### Sick leave\n\nTen days.",
    metadata={"source": "handbook.md"},
)


@pytest.mark.parametrize("strategy", sorted(STRATEGIES))
def test_every_strategy_respects_size_and_keeps_metadata(strategy):
    chunks = split_documents([MARKDOWN], chunk_size=30, chunk_overlap=5, strategy=strategy)
    assert chunks
    assert all(len(c.page_content) <= 30 for c in chunks)
    assert all(c.metadata["source"] == "handbook.md" for c in chunks)


def test_markdown_strategy_labels_chunks_with_their_section():
    chunks = split_documents([MARKDOWN], chunk_size=500, chunk_overlap=0, strategy="markdown")
    sections = {c.metadata.get("section"): c.page_content for c in chunks}
    assert set(sections) == {"Handbook", "Leave", "Leave > Sick leave"}
    assert "24 days" in sections["Leave"]
    assert "Ten days" not in sections["Leave"]  # each section is its own chunk


def test_markdown_strategy_keeps_a_table_in_one_chunk():
    docx_chunks = chunk_path(SAMPLE / "northwind_travel_expense_policy.docx",
                             Settings(_env_file=None, chunk_strategy="markdown"))
    [hotel] = [c for c in docx_chunks if c.metadata.get("section") == "2. Hotel Limits"]
    assert "| London | 280 |" in hotel.page_content
    assert "| Any other city | 160 |" in hotel.page_content


def test_unknown_strategy_is_rejected():
    with pytest.raises(ValueError, match="Unknown chunk strategy"):
        split_documents([MARKDOWN], 100, 0, strategy="magic")


# ---------------------------------------------------------------
# Metadata, ids and the pipeline
# ---------------------------------------------------------------
@pytest.mark.parametrize(
    ("metadata", "label"),
    [
        ({"source": "a.md", "section": "Leave > Sick leave"}, "a.md — Leave > Sick leave"),
        ({"source": "a.pdf", "page": 0}, "a.pdf — Page 1"),
        ({"source": "offices.csv", "row": 3}, "offices.csv — Row 3"),
        ({}, "unknown"),
    ],
)
def test_source_label(metadata, label):
    assert source_label(metadata) == label


def test_context_shows_the_section_for_citations():
    doc = Document("24 days.", metadata={"source": "a.md", "section": "Leave"})
    assert format_context([doc]) == "[1] (source: a.md — Leave)\n24 days."


def test_same_text_in_different_sections_gets_different_ids():
    a = Document("Ask HR.", metadata={"source": "a.md", "section": "Leave", "start_index": 0})
    b = Document("Ask HR.", metadata={"source": "a.md", "section": "Pension", "start_index": 0})
    assert chunk_id(a) != chunk_id(b)


def test_ingest_stores_rich_metadata(tmp_path):
    settings = Settings(_env_file=None, chroma_path=str(tmp_path / "chroma"),
                        image_descriptions="off")
    store = get_vector_store(settings, DeterministicFakeEmbedding(size=32))

    count = ingest(SAMPLE, store, settings)

    metadatas = store.get(include=["metadatas"])["metadatas"]
    assert len(metadatas) == count
    assert {m["file_type"] for m in metadatas} == {"md", "docx", "html", "csv", "pdf"}
    assert all("ingested_at" in m for m in metadatas)
    assert any(m.get("section") == "Health insurance" for m in metadatas)
    assert any(m.get("row") == 3 for m in metadatas)


# ---------------------------------------------------------------
# The chunking experiment (scripts/compare_chunking.py)
# ---------------------------------------------------------------
def test_experiment_scores_hits_and_rank():
    chunks = [Document("Paid leave: 24 days."), Document("Gym: 50 USD per month.")]
    questions = [{"question": "Paid leave: 24 days.", "expect": "24 days"},
                 {"question": "Unrelated", "expect": "not in any chunk"}]

    score = evaluate(chunks, questions, DeterministicFakeEmbedding(size=32), top_k=1)

    assert score == {"hit_rate": 0.5, "mrr": 0.5}  # identical text embeds identically → rank 1
    assert chunk_stats(chunks) == {"chunks": 2, "avg_chars": 21, "max_chars": 22}
