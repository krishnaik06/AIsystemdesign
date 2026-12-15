"""The modular RAG chatbot, tested end to end OFFLINE with fake models."""

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore

from app.cli import format_sources
from app.config import ROOT, Settings
from app.generation.generator import HISTORY_LIMIT, classify_question, recent
from app.generation.prompts import format_context
from app.graph.builder import build_graph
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
        "northwind_benefits_faq.html",
        "northwind_employee_handbook.md",
        "northwind_it_security_policy.md",
        "northwind_offices.csv",
        "northwind_travel_expense_policy.docx",
        "northwind_annual_report_2026.pdf",  # Section 10
    }


def test_chunks_respect_size_and_keep_metadata():
    chunks = split_documents(load_path(SAMPLE), chunk_size=300, chunk_overlap=50)
    assert len(chunks) > 2
    assert all(len(c.page_content) <= 300 for c in chunks)
    assert all("source" in c.metadata and "start_index" in c.metadata for c in chunks)


def test_ingest_twice_does_not_duplicate(tmp_path):
    settings = Settings(_env_file=None, chroma_path=str(tmp_path / "chroma"),
                        image_descriptions="off")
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


def sample_retriever(top_k: int = 3):
    store = InMemoryVectorStore.from_documents(
        split_documents(load_path(SAMPLE), 800, 150), FAKE_EMBEDDINGS
    )
    return get_retriever(store, top_k=top_k)


def test_document_question_goes_retrieve_then_generate():
    # The fake LLM replies in order: 1st call = the router, 2nd call = the answer.
    fake_llm = FakeListChatModel(responses=["documents", "You get 24 days of paid leave [1]."])
    graph = build_graph(fake_llm, sample_retriever(top_k=3))

    result = graph.invoke({"question": "How many days of paid leave do I get?"})

    assert result["route"] == "documents"
    assert result["answer"] == "You get 24 days of paid leave [1]."
    assert len(result["documents"]) == 3


def test_small_talk_goes_to_chat_without_documents():
    fake_llm = FakeListChatModel(responses=["chat", "Hi Asha! How can I help?"])
    graph = build_graph(fake_llm, sample_retriever())

    history = [HumanMessage("My name is Asha."), AIMessage("Nice to meet you, Asha!")]
    result = graph.invoke({"question": "Hello again!", "history": history})

    assert result["route"] == "chat"
    assert result["answer"] == "Hi Asha! How can I help?"
    assert result["documents"] == []


def test_general_question_is_answered_directly_without_documents():
    answer = "Machine learning lets computers learn patterns from data instead of fixed rules."
    fake_llm = FakeListChatModel(responses=["chat", answer])
    graph = build_graph(fake_llm, sample_retriever())

    result = graph.invoke({"question": "What is machine learning?"})

    assert result["route"] == "chat"
    assert result["answer"] == answer
    assert result["documents"] == []  # no search, no sources


def test_prompts_separate_general_questions_from_company_facts():
    from app.generation.prompts import CHAT_SYSTEM, ROUTER_SYSTEM

    assert "GENERAL questions" in ROUTER_SYSTEM  # the router sends them to chat
    assert "general questions" in CHAT_SYSTEM  # the chat node may answer them
    assert "Never invent facts about the company" in CHAT_SYSTEM  # but not company facts


@pytest.mark.parametrize(
    ("router_reply", "expected"),
    [("chat", "chat"), ("Chat.", "chat"), ("documents", "documents"), ("not sure", "documents")],
)
def test_router_falls_back_to_documents_when_unsure(router_reply, expected):
    llm = FakeListChatModel(responses=[router_reply])
    assert classify_question(llm, "anything") == expected


def test_history_is_trimmed_before_it_reaches_the_prompt():
    history = [HumanMessage(str(i)) for i in range(50)]
    assert len(recent(history)) == HISTORY_LIMIT
    assert recent(history)[-1].content == "49"
    assert recent(None) == []


def test_format_sources_shows_pages_from_1():
    docs = [Document("x", metadata={"source": "a.pdf", "page": 0}), Document("y")]
    assert format_sources(docs) == "  [1] a.pdf — Page 1\n  [2] unknown"
