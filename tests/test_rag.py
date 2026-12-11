"""The modular RAG chatbot, tested end to end OFFLINE with fake models."""

from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore

from app.cli import format_sources
from app.config import ROOT, Settings
from app.generation.prompts import format_context
from app.graph.builder import build_rag_graph
from app.graph.nodes import make_retrieve_node
from app.ingestion.chunker import split_documents
from app.ingestion.loaders import load_path
from app.ingestion.pipeline import ingest
from app.providers.vectorstore import get_vector_store
from app.retrieval.retriever import get_retriever

SAMPLE = ROOT / "data" / "sample"
FAKE_EMBEDDINGS = DeterministicFakeEmbedding(size=32)


def test_loader_reads_every_sample_file():
    docs = load_path(SAMPLE)
    assert {d.metadata["source"] for d in docs} == {
        "northwind_employee_handbook.md",
        "northwind_it_security_policy.md",
    }


def test_chunks_respect_size_and_keep_metadata():
    chunks = split_documents(load_path(SAMPLE), chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 2
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert all("source" in c.metadata and "start_index" in c.metadata for c in chunks)


def test_ingest_twice_does_not_duplicate(tmp_path):
    settings = Settings(_env_file=None, chroma_path=str(tmp_path / "chroma"))
    store = get_vector_store(settings, FAKE_EMBEDDINGS)

    first = ingest(SAMPLE, store, settings)
    ingest(SAMPLE, store, settings)  # same files again

    assert first > 0
    assert len(store.get()["ids"]) == first  # overwritten, not duplicated


def test_format_context_numbers_sources():
    docs = [Document("A", metadata={"source": "a.md"}), Document("B", metadata={"source": "b.md"})]
    assert format_context(docs) == "[1] (source: a.md)\nA\n\n[2] (source: b.md)\nB"


def test_retrieve_node_returns_top_k_documents():
    store = InMemoryVectorStore.from_documents(load_path(SAMPLE), FAKE_EMBEDDINGS)
    node = make_retrieve_node(get_retriever(store, top_k=1))
    assert len(node({"question": "How many leave days?"})["documents"]) == 1


def test_graph_end_to_end():
    store = InMemoryVectorStore.from_documents(
        split_documents(load_path(SAMPLE), 800, 150), FAKE_EMBEDDINGS
    )
    fake_llm = FakeListChatModel(responses=["You get 24 days of paid leave [1]."])
    graph = build_rag_graph(fake_llm, get_retriever(store, top_k=3))

    result = graph.invoke({"question": "How many days of paid leave do I get?"})

    assert result["answer"] == "You get 24 days of paid leave [1]."
    assert len(result["documents"]) == 3


def test_format_sources_shows_pages_from_1():
    docs = [Document("x", metadata={"source": "a.pdf", "page": 0}), Document("y")]
    assert format_sources(docs) == "  [1] a.pdf (page 1)\n  [2] unknown"
