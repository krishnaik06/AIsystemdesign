"""Section 3: the same tests run against EVERY vector database. All offline.

Chroma runs in a temporary folder, Qdrant in memory (its local mode, no server).
"""

import uuid

import pytest
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_qdrant import QdrantVectorStore
from pydantic import ValidationError
from qdrant_client import models

from app.config import ROOT, Settings
from app.graph.builder import build_graph
from app.ingestion.pipeline import chunk_id, ingest
from app.providers.vectorstore import clear_vector_store, get_vector_store, stored_metadatas
from app.retrieval.filters import chroma_filter, python_filter, qdrant_filter, to_native_filter
from app.retrieval.retriever import get_retriever, retrieve

SAMPLE = ROOT / "data" / "sample"
EMBEDDINGS = DeterministicFakeEmbedding(size=32)


@pytest.fixture(params=["chroma", "qdrant"])
def store(request, tmp_path):
    settings = Settings(
        _env_file=None,
        vector_store=request.param,
        collection_name=f"test_{uuid.uuid4().hex[:8]}",  # a fresh collection per test
        chroma_path=str(tmp_path / "chroma"),
        qdrant_path=":memory:",
    )
    return get_vector_store(settings, EMBEDDINGS)


def sources(documents) -> set[str]:
    return {d.metadata["source"] for d in documents}


# ---------------------------------------------------------------
# The factory
# ---------------------------------------------------------------
def test_one_setting_switches_the_database(store):
    assert isinstance(store, Chroma | QdrantVectorStore)


def test_an_unknown_database_is_rejected_at_startup():
    with pytest.raises(ValidationError):
        Settings(_env_file=None, vector_store="mongodb")


def test_chunk_ids_are_uuids_so_every_database_accepts_them():
    chunk = Document("x", metadata={"source": "a.md", "start_index": 0})
    assert str(uuid.UUID(chunk_id(chunk))) == chunk_id(chunk)


# ---------------------------------------------------------------
# Same behaviour on every database
# ---------------------------------------------------------------
def test_ingest_twice_does_not_duplicate(store):
    settings = Settings(_env_file=None, image_descriptions="off")
    first = ingest(SAMPLE, store, settings)
    ingest(SAMPLE, store, settings)

    assert first > 0
    assert len(stored_metadatas(store)) == first


def test_filter_by_one_file(store):
    ingest(SAMPLE, store, Settings(_env_file=None, image_descriptions="off"))
    retriever = get_retriever(store, top_k=10)

    found = retrieve(retriever, "Is there parking?", {"source": "northwind_offices.csv"})

    assert found
    assert sources(found) == {"northwind_offices.csv"}


def test_filter_by_several_values_and_keys(store):
    ingest(SAMPLE, store, Settings(_env_file=None, image_descriptions="off"))
    retriever = get_retriever(store, top_k=20)

    any_of = retrieve(retriever, "policy", {"file_type": ["docx", "html"]})
    both = retrieve(retriever, "hotel", {"file_type": "docx", "section": "2. Hotel Limits"})

    assert {d.metadata["file_type"] for d in any_of} == {"docx", "html"}
    assert [d.metadata["section"] for d in both] == ["2. Hotel Limits"]


def test_no_filter_searches_everything(store):
    ingest(SAMPLE, store, Settings(_env_file=None, image_descriptions="off"))
    assert len(sources(retrieve(get_retriever(store, top_k=40), "anything"))) > 1


def test_clear_empties_the_store_and_keeps_it_usable(store):
    settings = Settings(_env_file=None, image_descriptions="off")
    count = ingest(SAMPLE, store, settings)

    clear_vector_store(store)
    assert stored_metadatas(store) == []

    assert ingest(SAMPLE, store, settings) == count  # still works after clearing


def test_the_graph_passes_filters_to_the_search(store):
    ingest(SAMPLE, store, Settings(_env_file=None, image_descriptions="off"))
    llm = FakeListChatModel(responses=["documents", "Anna Schmidt [1]."])
    graph = build_graph(llm, get_retriever(store, top_k=4))

    result = graph.invoke({"question": "Who manages Berlin?",
                           "filters": {"source": "northwind_offices.csv"}})

    assert sources(result["documents"]) == {"northwind_offices.csv"}


# ---------------------------------------------------------------
# Translating the neutral filter into each database's language
# ---------------------------------------------------------------
def test_chroma_filter_language():
    assert chroma_filter({"source": "a.md"}) == {"source": "a.md"}
    assert chroma_filter({"file_type": ["pdf", "docx"], "row": 2}) == {
        "$and": [{"file_type": {"$in": ["pdf", "docx"]}}, {"row": 2}]
    }


def test_qdrant_filter_language():
    native = qdrant_filter({"source": "a.md", "file_type": ["pdf", "docx"]})
    assert native == models.Filter(must=[
        models.FieldCondition(key="metadata.source", match=models.MatchValue(value="a.md")),
        models.FieldCondition(key="metadata.file_type", match=models.MatchAny(any=["pdf", "docx"])),
    ])


def test_python_filter_for_the_in_memory_store():
    matches = python_filter({"file_type": ["md", "csv"], "source": "a.md"})
    assert matches(Document("x", metadata={"file_type": "md", "source": "a.md"}))
    assert not matches(Document("x", metadata={"file_type": "pdf", "source": "a.md"}))


def test_empty_filter_means_no_filter():
    assert to_native_filter(InMemoryVectorStore(EMBEDDINGS), {}) is None


# ---------------------------------------------------------------
# ANN theory, made concrete (scripts/ann_demo.py)
# ---------------------------------------------------------------
def test_ivf_trades_recall_for_speed():
    from scripts.ann_demo import IVFIndex, exact_search, make_data, recall

    vectors, queries = make_data(n=3000, dim=16, queries=20)
    index = IVFIndex(vectors, n_lists=30)

    for query in queries:
        truth = exact_search(vectors, query, k=5)
        everything, scanned_all = index.search(query, k=5, nprobe=30)
        _, scanned_one = index.search(query, k=5, nprobe=1)
        assert recall(everything, truth) == 1.0  # searching every list = exact search
        assert scanned_one < scanned_all  # one list = far fewer vectors compared
