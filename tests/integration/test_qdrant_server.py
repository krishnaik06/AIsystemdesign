"""Section 13: DocuMind against a REAL Qdrant server (Docker), not the in-process copy.

The unit tests use Qdrant's local mode (":memory:"): the same Python API, but the work is
done in this process. A server is a different program, reached over HTTP, and a few
things only show up there:

    the data outlives the client     a new connection (another API server) sees it
    filters run on the server        the tenant scope is applied by Qdrant, not by us
    several writers at once          two clients writing to one collection
    the whole request                ingest → search → answer, through a real database

Embeddings are KeywordEmbeddings (tests/fakes.py): free and offline, and similar enough
to real ones that "which chunk comes first" is a fair question.
"""

import importlib.metadata
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient

from app.auth.access import AccessDenied, scoped
from app.auth.users import EVERYONE, User
from app.config import ROOT
from app.graph.builder import graph_from_store
from app.ingestion.pipeline import ingest
from app.providers.vectorstore import count_chunks, delete_chunks, stored_metadatas
from app.retrieval.retriever import get_retriever, make_retriever, retrieve
from tests.fakes import KeywordEmbeddings, ScriptedLLM, answer_json

SAMPLE = ROOT / "data" / "sample"
HANDBOOK = SAMPLE / "northwind_employee_handbook.md"
ALICE = User(id="northwind:alice", tenant="northwind", name="alice")
BOB = User(id="acme:bob", tenant="acme", name="bob")  # another company, no extra groups


def minor(version: str) -> tuple[int, int]:
    major, minor_, *_ = version.lstrip("v").split(".")
    return int(major), int(minor_)


def test_the_server_version_matches_the_client(qdrant_url):
    # The first thing this layer caught: docker-compose.yml said qdrant/qdrant:latest, the
    # server moved on to 1.20 while qdrant-client stayed at 1.15, and Qdrant only WARNS
    # ("incompatible"). Pin the image; this test says when the two drift apart.
    server = QdrantClient(url=qdrant_url, check_compatibility=False).info().version
    client = importlib.metadata.version("qdrant-client")
    (s_major, s_minor), (c_major, c_minor) = minor(server), minor(client)
    assert s_major == c_major and abs(s_minor - c_minor) <= 1, (
        f"Qdrant server {server}, client {client}: pin the image in docker-compose.yml")


def test_ingest_stores_every_chunk_once(qdrant_store, qdrant_settings):
    first = ingest(SAMPLE, qdrant_store, qdrant_settings)
    again = ingest(SAMPLE, qdrant_store, qdrant_settings)  # same ids: overwritten

    assert first == again > 0
    assert count_chunks(qdrant_store) == first


def test_a_new_connection_sees_the_same_data(qdrant_store, qdrant_settings):
    stored = ingest(HANDBOOK, qdrant_store, qdrant_settings)

    # A brand-new client: what a second API server (or tomorrow's restart) would open.
    other = QdrantClient(url=qdrant_settings.qdrant_url)
    assert other.count(qdrant_settings.collection_name).count == stored
    other.close()


def test_the_closest_chunk_comes_first(qdrant_store, qdrant_settings):
    ingest(SAMPLE, qdrant_store, qdrant_settings)

    found = qdrant_store.similarity_search("How many days of annual leave do employees get?", k=3)

    assert found[0].metadata["source"] == "northwind_employee_handbook.md"
    assert "3.1 Paid Leave" in found[0].metadata["section"]


def test_the_tenant_scope_is_applied_by_the_server(qdrant_store, qdrant_settings):
    # Two companies upload the SAME files. Bob's company keeps them for HR only.
    ingest(SAMPLE, qdrant_store, qdrant_settings, tenant="northwind")
    ingest(SAMPLE, qdrant_store, qdrant_settings, tenant="acme", group="hr")
    retriever = get_retriever(qdrant_store, top_k=10)
    question = "How many days of annual leave do employees get?"

    alices = retrieve(retriever, question, scoped(None, ALICE))
    bobs = retrieve(retriever, question, scoped(None, BOB))

    assert alices and {d.metadata["tenant"] for d in alices} == {"northwind"}
    assert bobs == []  # acme's copy is for "hr", and Bob is only in "everyone"
    with pytest.raises(AccessDenied):  # a request may never pick its own scope
        scoped({"tenant": "acme"}, ALICE)


def test_deleting_one_tenant_keeps_the_others(qdrant_store, qdrant_settings):
    northwind = ingest(HANDBOOK, qdrant_store, qdrant_settings, tenant="northwind")
    ingest(HANDBOOK, qdrant_store, qdrant_settings, tenant="acme")

    delete_chunks(qdrant_store, {"tenant": "acme"})

    assert count_chunks(qdrant_store) == northwind
    assert {m["tenant"] for m in stored_metadatas(qdrant_store)} == {"northwind"}


def test_two_writers_share_one_collection(qdrant_store, qdrant_settings):
    # Local mode locks its folder: one process at a time. A server takes many writers,
    # which is why production runs one (Section 3). Here: two clients, four uploads at once.
    writers = [QdrantVectorStore(client=QdrantClient(url=qdrant_settings.qdrant_url),
                                 collection_name=qdrant_settings.collection_name,
                                 embedding=KeywordEmbeddings()) for _ in range(2)]
    tenants = ["t1", "t2", "t3", "t4"]

    with ThreadPoolExecutor(4) as pool:
        counts = list(pool.map(
            lambda i: ingest(HANDBOOK, writers[i % 2], qdrant_settings, tenant=tenants[i]),
            range(4)))

    assert count_chunks(qdrant_store) == sum(counts)
    assert {m["tenant"] for m in stored_metadatas(qdrant_store)} == set(tenants)


def test_a_question_answered_end_to_end(qdrant_store, qdrant_settings):
    ingest(SAMPLE, qdrant_store, qdrant_settings)
    llm = ScriptedLLM(replies=["documents", answer_json(
        "Full-time employees get 24 days of paid leave a year [1].", (1, "24 days"))])
    graph = graph_from_store(qdrant_store, llm, qdrant_settings.model_copy(update={"top_k": 3}))

    result = graph.invoke({"question": "How many days of annual leave do employees get?"})

    passage = result["documents"][0]
    assert passage.metadata["source"] == "northwind_employee_handbook.md"
    assert "24 days" in passage.page_content  # the quote really is in passage [1]
    assert "24 days" in result["answer"] and llm.unused == 0
    assert passage.metadata["group"] == EVERYONE


def test_a_search_without_scope_is_refused_when_auth_is_on(qdrant_store, qdrant_settings):
    ingest(HANDBOOK, qdrant_store, qdrant_settings)
    retriever = make_retriever(qdrant_store, qdrant_settings.model_copy(update={"auth": "on"}))

    with pytest.raises(Exception, match="tenant"):  # fail closed: no scope, no search
        retriever.invoke("annual leave")
    assert retriever.invoke("annual leave", filters=scoped(None, ALICE))
