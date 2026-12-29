"""Section 10: multi-modal and multi-source RAG, tested OFFLINE.

    PDFs          tables found as tables · page text without them · PDF_PARSER=text
    images        described by a (fake) vision model · saved for the UI · logos skipped
    chunking      tables split between rows, header repeated · descriptions kept whole
    the database  CSV files become tables · the schema lists values · rebuilt when data changes
    API, UI, CLI  content_type and image on sources · GET /images · the content_type filter

No vision model is called: the describer is a plain function, or a scripted chat model.
"""

import base64
import io
import os
import sqlite3

import pytest
from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from PIL import Image

from app.api.main import create_app
from app.api.services import ChatService, DocumentService, Services
from app.cli import filters_from
from app.config import ROOT, Settings
from app.generation.generator import describe_image
from app.generation.prompts import load_prompt
from app.graph.builder import build_graph
from app.ingestion import pipeline
from app.ingestion.chunker import split_documents, split_table
from app.ingestion.loaders import LoadOptions, load_file, load_path
from app.ingestion.metadata import source_label
from app.ingestion.pipeline import ingest, load_options
from app.retrieval.retriever import retrieve
from app.tools.database import SqlDatabase, column_type, load_csv_table

REPORT = ROOT / "data" / "sample" / "northwind_annual_report_2026.pdf"
EMBEDDINGS = DeterministicFakeEmbedding(size=32)


def png(width: int, height: int) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), "steelblue").save(buffer, format="PNG")
    return buffer.getvalue()


class Describer:
    """A fake vision model: remembers what it was shown, answers with a fixed text."""

    def __init__(self, reply: str = "A bar chart. Berlin 2026: 73."):
        self.reply, self.calls = reply, []

    def __call__(self, image: bytes, mime: str, context: str) -> str:
        self.calls.append((image, mime, context))
        return self.reply


# ---------------------------------------------------------------
# PDFs: tables
# ---------------------------------------------------------------
def test_layout_parser_gives_each_table_its_own_document_with_its_caption():
    documents = load_file(REPORT)  # default: PDF_PARSER=layout, no image descriptions
    tables = [d for d in documents if d.metadata["content_type"] == "table"]
    assert [(t.metadata["page"], t.metadata["table"]) for t in tables] == [(0, 1), (1, 2)]
    first = tables[0].page_content
    assert first.startswith("Table 1: Revenue by region and quarter")
    assert "| Region | Q1 | Q2 | Q3 | Q4 | Total |\n| --- |" in first
    assert "| Europe | 1,140 | 1,180 | 1,260 | 1,410 | 4,990 |" in first


def test_page_text_is_read_without_the_tables_so_nothing_appears_twice():
    pages = [d for d in load_file(REPORT) if d.metadata["content_type"] == "text"]
    assert [p.metadata["page"] for p in pages] == [0, 1, 2]
    assert "Revenue by region" in pages[0].page_content  # the heading stays
    assert "1,140" not in pages[0].page_content  # the table's cells don't


def test_the_text_parser_is_section_2s_loader_tables_and_all():
    documents = load_file(REPORT, LoadOptions(pdf_parser="text"))
    assert {d.metadata["content_type"] for d in documents} == {"text"}
    assert "1,140" in documents[0].page_content  # the numbers are there, but as loose words
    assert "| Europe |" not in documents[0].page_content


# ---------------------------------------------------------------
# PDFs and files: images
# ---------------------------------------------------------------
def test_pdf_images_are_described_saved_and_numbered_as_figures(tmp_path):
    describe = Describer("A pie chart: Enterprise 52%, Mid-market 31%, Small business 17%.")
    documents = load_file(REPORT, LoadOptions(describe=describe, image_dir=tmp_path))
    images = [d for d in documents if d.metadata["content_type"] == "image"]
    assert [(i.metadata["page"], i.metadata["figure"]) for i in images] == [(1, 1), (2, 2)]
    assert images[0].page_content.startswith("Figure 1 (page 2): A pie chart: Enterprise 52%")
    name = images[0].metadata["image"]
    assert name == "northwind_annual_report_2026-p2-1.png"
    assert (tmp_path / name).read_bytes().startswith(b"\x89PNG")  # kept for the UI

    image, mime, context = describe.calls[0]
    assert mime == "image/png" and image.startswith(b"\x89PNG")
    assert max(Image.open(io.BytesIO(image)).size) <= 1024  # shrunk before sending
    assert "page 2" in context and "customer segments" in context  # the page's own words


def test_an_image_the_model_calls_decorative_is_dropped(tmp_path):
    documents = load_file(REPORT, LoadOptions(describe=Describer(""), image_dir=tmp_path))
    assert not [d for d in documents if d.metadata["content_type"] == "image"]
    assert not list(tmp_path.iterdir())


def test_without_a_describer_images_are_skipped():
    documents = load_file(REPORT)
    assert "image" not in {d.metadata["content_type"] for d in documents}


def test_an_image_file_is_described_and_tiny_icons_are_skipped(tmp_path):
    (tmp_path / "org-chart.png").write_bytes(png(400, 300))
    (tmp_path / "icon.png").write_bytes(png(32, 32))
    describe = Describer("An org chart: Sofia Rossi heads Engineering.")
    options = LoadOptions(describe=describe, image_dir=tmp_path / "images")

    assert load_file(tmp_path / "icon.png", options) == []
    [document] = load_file(tmp_path / "org-chart.png", options)
    assert document.page_content == "An org chart: Sofia Rossi heads Engineering."
    assert document.metadata == {"source": "org-chart.png", "file_type": "png",
                                 "content_type": "image", "image": "org-chart.png"}
    assert len(describe.calls) == 1  # the icon never reached the model
    assert load_file(tmp_path / "org-chart.png") == []  # no describer: nothing to index


def test_describe_image_sends_the_picture_inside_the_message():
    seen = []

    class Recording(FakeListChatModel):
        def _call(self, messages, *args, **kwargs):
            seen.append(messages)
            return super()._call(messages, *args, **kwargs)

    llm = Recording(responses=["A line chart of sales.", "SKIP"])
    assert describe_image(llm, b"\x89PNG-bytes", "image/png", "report.pdf, page 1") \
        == "A line chart of sales."
    system, human = seen[0]
    assert "search index" in system.content
    text, picture = human.content
    assert text == {"type": "text", "text": "Where the image is: report.pdf, page 1"}
    url = picture["image_url"]["url"]
    assert url.startswith("data:image/png;base64,")
    assert base64.b64decode(url.split(",", 1)[1]) == b"\x89PNG-bytes"
    assert describe_image(llm, b"x", "image/png", "") == ""  # SKIP → nothing to keep


# ---------------------------------------------------------------
# Chunking and labels
# ---------------------------------------------------------------
TABLE = Document(
    "Table 3: Desks\n\n| Office | Desks |\n| --- | --- |\n"
    + "\n".join(f"| Office {n:02d} | {n * 10} |" for n in range(1, 31)),
    metadata={"source": "r.pdf", "page": 4, "content_type": "table", "table": 3})


def test_a_long_table_is_split_between_rows_with_caption_and_header_repeated():
    pieces = split_table(TABLE, chunk_size=200)
    assert len(pieces) > 2
    for piece in pieces:
        assert len(piece.page_content) <= 200
        assert piece.page_content.startswith("Table 3: Desks\n\n| Office | Desks |\n| --- |")
        assert piece.metadata["table"] == 3
    rows = [line for p in pieces for line in p.page_content.splitlines()[4:]]
    assert rows == TABLE.page_content.splitlines()[4:]  # every row once, in order
    assert len({p.metadata["start_index"] for p in pieces}) == len(pieces)  # unique ids


def test_tables_and_descriptions_skip_the_text_strategy():
    description = Document("Figure 1 (page 2): " + "a long description. " * 80,
                           metadata={"source": "r.pdf", "content_type": "image", "figure": 1})
    text = Document("word " * 400, metadata={"source": "r.pdf", "content_type": "text"})
    chunks = split_documents([text, TABLE, description], 300, 50, "recursive")
    kinds = [c.metadata["content_type"] for c in chunks]
    assert kinds.count("image") == 1  # never cut, however long
    assert chunks[kinds.index("image")].page_content == description.page_content
    assert all(len(c.page_content) <= 300 for c in chunks if c.metadata["content_type"] != "image")
    assert all("start_index" in c.metadata for c in chunks)


def test_labels_name_the_table_or_figure():
    assert source_label({"source": "r.pdf", "page": 1, "table": 2}) == "r.pdf — Page 2 — Table 2"
    assert source_label({"source": "r.pdf", "page": 2, "figure": 1}) == "r.pdf — Page 3 — Figure 1"


# ---------------------------------------------------------------
# The pipeline
# ---------------------------------------------------------------
def test_load_options_follow_the_settings_and_make_no_model_until_needed(monkeypatch):
    def no_model(*args, **kwargs):
        raise AssertionError("a model was created before any image needed one")

    monkeypatch.setattr("app.providers.llm.get_llm", no_model)
    settings = Settings(_env_file=None, pdf_parser="text", image_descriptions="off")
    options = load_options(settings)
    assert options.pdf_parser == "text" and options.describe is None
    assert options.image_dir == ROOT / "storage" / "images" / "northwind"  # Section 11: a tenant's
    on = settings.model_copy(update={"image_descriptions": "llm", "vision_model": "gpt-4o"})
    assert load_options(on).describe is not None  # made, not called: still no model
    assert load_options(on, describe_images=False).describe is None  # `inspect` is free


def test_ingest_stores_text_tables_and_figures_once(settings, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)  # images go to tmp_path/storage/images
    store = InMemoryVectorStore(EMBEDDINGS)
    on = settings.model_copy(update={"image_descriptions": "llm"})
    llm = FakeListChatModel(responses=["A pie chart: Enterprise 52%.", "A bar chart: Berlin 73."])
    count = ingest(REPORT, store, on, llm)
    assert ingest(REPORT, store, on, llm) == count  # same ids: replaced, not duplicated
    stored = [d["metadata"] for d in store.store.values()]
    assert len(stored) == count
    assert sorted(m["content_type"] for m in stored if m["content_type"] != "text") \
        == ["image", "image", "table", "table"]
    assert (tmp_path / "storage" / "images" / "northwind"  # Section 11: the tenant's folder
            / "northwind_annual_report_2026-p3-2.png").exists()


def test_search_can_be_limited_to_tables(settings):
    store = InMemoryVectorStore(EMBEDDINGS)
    ingest(REPORT, store, settings)
    retriever = store.as_retriever(search_kwargs={"k": 10})
    found = retrieve(retriever, "revenue by region", {"content_type": ["table"]})
    assert found and {d.metadata["content_type"] for d in found} == {"table"}


# ---------------------------------------------------------------
# The database: more data from CSV files
# ---------------------------------------------------------------
@pytest.fixture
def database(tmp_path) -> SqlDatabase:
    return SqlDatabase(tmp_path / "northwind.db")


def test_every_csv_in_data_database_becomes_a_table(database):
    assert database.run("SELECT COUNT(*) FROM expense_claims").rows == [(300,)]
    assert database.run("SELECT COUNT(*) FROM budgets").rows == [(36,)]
    travel = database.run(
        "SELECT d.name, ROUND(SUM(c.amount_usd), 2) FROM expense_claims c "
        "JOIN employees e ON e.id = c.employee_id JOIN departments d ON d.id = e.department_id "
        "WHERE c.category = 'travel' AND c.status = 'approved' GROUP BY d.name")
    assert len(travel.rows) == 6  # the CSV joins the tables written in SQL


def test_csv_columns_get_the_type_their_values_fit():
    assert column_type(["1", "2", ""]) == "INTEGER"
    assert column_type(["1", "2.50"]) == "REAL"
    assert column_type(["2026-01-05", "7"]) == "TEXT"


def test_a_csv_with_names_sql_cannot_take_is_refused(tmp_path):
    bad = tmp_path / "sales.csv"
    bad.write_text("region,total sales\nEU,5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="'total sales' can't be a table or column name"):
        load_csv_table(sqlite3.connect(":memory:"), bad)


def test_the_schema_lists_row_counts_and_the_values_of_short_text_columns(database):
    schema = database.schema()
    assert "CREATE TABLE expense_claims (\n    -- loaded from data/database/expense_claims.csv" \
        in schema
    assert "-- 300 rows" in schema
    assert ("-- values of category: 'client entertainment', 'equipment', 'lodging', 'meals', "
            "'training', 'travel'") in schema
    assert "-- values of status: 'approved', 'pending', 'rejected'" in schema
    assert "values of name: 'Engineering'" in schema  # departments: 6 names, listed
    assert "values of job_title" not in schema  # too many to list
    assert "values of claim_date" not in schema


def test_the_schema_is_read_through_the_walls(database):
    """describe_table needs no PRAGMA, so the authorizer can keep refusing every PRAGMA."""
    with pytest.raises(sqlite3.DatabaseError, match="not authorized"):
        database.run("SELECT * FROM pragma_table_info('budgets')")


def test_the_database_is_rebuilt_when_its_data_changes(database):
    database.ensure()
    os.utime(database.path, (1, 1))  # pretend it was built long before the CSV files
    database.ensure()
    assert database.path.stat().st_mtime > 1  # rebuilt from the newer files
    built = database.path.stat().st_mtime
    database.ensure()
    assert database.path.stat().st_mtime == built  # up to date: left alone


def test_the_sql_prompt_uses_the_listed_values():
    sql = load_prompt("sql")
    assert sql.version == "v2" and "use those values exactly" in sql.system
    assert "expense claims" in load_prompt("router").system
    assert "several sources" in load_prompt("agent").system


def test_a_spending_question_runs_on_the_csv_table(database):
    sql = ("SELECT ROUND(SUM(amount_usd), 2) AS spent FROM expense_claims "
           "WHERE category = 'travel' AND status = 'approved'")
    llm = FakeListChatModel(responses=["database", sql, '{"answerable": true, "answer": '
                                       '"See [1].", "citations": []}'])
    retriever = InMemoryVectorStore(EMBEDDINGS).as_retriever()
    result = build_graph(llm, retriever, database=database).invoke(
        {"question": "How much was spent on travel?"})
    assert result["sql"] == sql and result["actions"][-1] == "query database → 1 row"


# ---------------------------------------------------------------
# API and CLI
# ---------------------------------------------------------------
def api_client(settings, tmp_path, documents) -> TestClient:
    class Fixed:
        def invoke(self, state, *args, **kwargs):
            return {"answer": "See [1].", "route": "documents", "documents": documents}

    settings = settings.model_copy(update={"image_dir": str(tmp_path / "images")})
    services = Services(settings, ChatService(Fixed()),
                        DocumentService(InMemoryVectorStore(EMBEDDINGS), settings))
    return TestClient(create_app(services), raise_server_exceptions=False)


def test_sources_say_what_kind_of_passage_they_are(settings, tmp_path):
    figure = Document("Figure 1 (page 2): a pie chart.", metadata={
        "source": "r.pdf", "page": 1, "figure": 1, "content_type": "image", "image": "r-p2-1.png"})
    table = Document("Table 1\n\n| a |\n| --- |", metadata={
        "source": "r.pdf", "page": 0, "table": 1, "content_type": "table"})
    with api_client(settings, tmp_path, [figure, table]) as client:
        sources = client.post("/chat", json={"message": "q"}).json()["sources"]
    assert [(s["content_type"], s["image"], s["label"]) for s in sources] == [
        ("image", "r-p2-1.png", "r.pdf — Page 2 — Figure 1"),
        ("table", None, "r.pdf — Page 1 — Table 1")]


def test_images_are_served_and_nothing_else_is(settings, tmp_path):
    (tmp_path / "images" / "northwind").mkdir(parents=True)  # Section 11: the tenant's folder
    (tmp_path / "images" / "northwind" / "r-p2-1.png").write_bytes(png(120, 120))
    (tmp_path / "secret.png").write_bytes(b"not for you")
    with api_client(settings, tmp_path, []) as client:
        response = client.get("/images/r-p2-1.png")
        assert response.status_code == 200 and response.headers["content-type"] == "image/png"
        assert response.content.startswith(b"\x89PNG")
        for name in ["missing.png", "notes.txt"]:
            response = client.get(f"/images/{name}")
            assert response.status_code == 404, name
            assert response.json()["error"]["code"] == "image_not_found"
        # "../secret.png" is not even a route: the "/" makes it another path
        assert client.get("/images/..%2Fsecret.png").status_code == 404


def test_the_api_and_cli_accept_a_content_type_filter():
    from app.api.schemas import Filters

    assert Filters(content_type=["table"]).as_dict() == {"content_type": ["table"]}

    class Args:
        source, file_type, content_type = None, None, ["image"]

    assert filters_from(Args) == {"content_type": ["image"]}


def test_images_are_upload_types_now():
    from app.ingestion.loaders import SUPPORTED

    assert {".png", ".jpg", ".jpeg", ".pdf"} <= SUPPORTED


def test_the_sample_folder_loads_with_the_report(tmp_path):
    sources = {d.metadata["source"] for d in load_path(ROOT / "data" / "sample")}
    assert "northwind_annual_report_2026.pdf" in sources


# ---------------------------------------------------------------
# GraphRAG (scripts/graphrag_demo.py): the concept, in a few lines
# ---------------------------------------------------------------
def test_a_knowledge_graph_answers_by_walking_edges(database):
    from scripts.graphrag_demo import KnowledgeGraph, graph_from_database

    graph = KnowledgeGraph()
    graph.add("Tom Becker", "works in", "Engineering")
    graph.add("Engineering", "is headed by", "Sofia Rossi")
    graph.add("Sofia Rossi", "is based in", "Seattle")
    question = "Who heads the department Tom Becker works in?"
    assert graph.entities_in(question) == ["tom becker"]
    assert graph.around(["tom becker"], hops=1) == [("Tom Becker", "works in", "Engineering")]
    two_hops = graph.around(["tom becker"], hops=2)
    assert ("Engineering", "is headed by", "Sofia Rossi") in two_hops  # the answer: 2 hops
    assert ("Sofia Rossi", "is based in", "Seattle") not in two_hops  # 3 hops away

    database.ensure()
    company = graph_from_database(database.path)
    assert ("Engineering", "is headed by", "Sofia Rossi") in company.around(["tom becker"])
