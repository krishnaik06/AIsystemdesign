"""Section 4: hybrid search, reranking, query transformations, parents, contextual chunks.

Everything runs offline: fake embeddings, and a fake LLM that replies from a script.
"""

import json
import sys

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.vectorstores import InMemoryVectorStore

from app.config import ROOT, Settings
from app.graph.builder import build_graph, graph_from_store
from app.ingestion.chunker import split_documents
from app.ingestion.contextual import add_headers, add_llm_context
from app.ingestion.loaders import load_path
from app.ingestion.pipeline import ingest
from app.retrieval.corpus import Corpus
from app.retrieval.hybrid import BM25, HybridRetriever, reciprocal_rank_fusion, tokenize
from app.retrieval.parents import ParentExpander
from app.retrieval.query_transform import lines, transform_query
from app.retrieval.reranker import (
    CrossEncoderReranker,
    LLMReranker,
    get_reranker,
    load_cross_encoder,
    parse_scores,
)

SAMPLE = ROOT / "data" / "sample"
EMBEDDINGS = DeterministicFakeEmbedding(size=32)


def doc(text: str, source: str = "a.md", **meta) -> Document:
    return Document(page_content=text, metadata={"source": source, **meta})


@pytest.fixture(scope="module")
def sample_store() -> InMemoryVectorStore:
    settings = Settings(_env_file=None, openrouter_api_key="sk-test", image_descriptions="off")
    store = InMemoryVectorStore(EMBEDDINGS)
    ingest(SAMPLE, store, settings)
    return store


# ---------------------------------------------------------------
# BM25 + Reciprocal Rank Fusion
# ---------------------------------------------------------------
def test_tokenize_lowercases_and_drops_common_words():
    assert tokenize("What is the MFA policy?") == ["mfa", "policy"]


def test_bm25_ranks_the_rare_exact_term_first():
    docs = [doc("Our policy covers many things. Policy, policy."),
            doc("Multi-factor authentication (MFA) is mandatory."),
            doc("Leave policy: 24 days.")]
    found = BM25(docs).search("MFA policy", k=3)
    # "mfa" is in 1 chunk, "policy" in 2: the rarer word counts more, even said only once.
    assert "MFA" in found[0].page_content


def test_bm25_returns_nothing_without_shared_words():
    assert BM25([doc("Paid leave is 24 days.")]).search("parking garage", k=3) == []


def test_rrf_rewards_chunks_found_by_both_searches():
    a, b, c = doc("A"), doc("B"), doc("C")
    fused = reciprocal_rank_fusion([[a, b], [b, c]])
    assert [d.page_content for d in fused] == ["B", "A", "C"]
    assert fused[0].metadata["fusion_score"] == round(1 / 62 + 1 / 61, 4)


def test_hybrid_finds_an_exact_term(sample_store):
    retriever = HybridRetriever(vector_store=sample_store, k=4, mode="hybrid")
    found = retriever.invoke("Which office is at Torstraße 88?")
    # Fake embeddings are random, so only BM25 can find it: RRF still puts it near the top.
    assert any("Torstraße 88" in d.page_content for d in found[:2])


def test_vector_mode_skips_keyword_search(sample_store):
    found = HybridRetriever(vector_store=sample_store, k=4, mode="vector").invoke("Torstraße")
    assert len(found) == 4
    assert all("fusion_score" not in d.metadata for d in found)


def test_hybrid_respects_metadata_filters(sample_store):
    retriever = HybridRetriever(vector_store=sample_store, k=10)
    found = retriever.invoke("leave days parking", filters={"source": "northwind_offices.csv"})
    assert found and {d.metadata["source"] for d in found} == {"northwind_offices.csv"}


def test_keyword_index_refreshes_after_ingest():
    store = InMemoryVectorStore(EMBEDDINGS)
    retriever = HybridRetriever(vector_store=store, k=3)
    assert retriever.invoke("MFA") == []
    store.add_documents([doc("MFA is mandatory for email.")])
    assert "MFA" in retriever.invoke("MFA")[0].page_content  # rebuilt: the count changed


# ---------------------------------------------------------------
# Rerankers
# ---------------------------------------------------------------
def test_llm_reranker_reorders_by_score():
    docs = [doc("one"), doc("two"), doc("three")]
    llm = FakeListChatModel(responses=["1: 2\n2: 9\n3: 5"])
    best = LLMReranker(llm).rerank("question", docs, top_n=2)
    assert [d.page_content for d in best] == ["two", "three"]
    assert best[0].metadata["rerank_score"] == 9


def test_llm_reranker_keeps_the_search_order_when_the_reply_is_unreadable():
    docs = [doc("one"), doc("two"), doc("three")]
    best = LLMReranker(FakeListChatModel(responses=["I can't rate these."])).rerank("q", docs, 2)
    assert [d.page_content for d in best] == ["one", "two"]


def test_parse_scores_accepts_common_formats():
    assert parse_scores("[2] = 7\n1: 3.5\n9: 10", count=3) == [3.5, 7.0, -1.0]


def test_cross_encoder_reranker_uses_the_model_scores():
    class FakeModel:
        def predict(self, pairs):
            return [len(text) for _, text in pairs]  # longer text = "more relevant"

    best = CrossEncoderReranker(FakeModel()).rerank("q", [doc("aa"), doc("aaaa")], top_n=1)
    assert best[0].page_content == "aaaa"


def test_reranker_factory(settings, monkeypatch):
    llm = FakeListChatModel(responses=["x"])
    assert get_reranker(settings.model_copy(update={"reranker": "none"}), llm) is None
    assert isinstance(get_reranker(settings.model_copy(update={"reranker": "llm"}), llm),
                      LLMReranker)
    # Without the optional extra, the error says how to install it.
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    load_cross_encoder.cache_clear()
    with pytest.raises(RuntimeError, match="uv sync --extra rerank"):
        get_reranker(settings.model_copy(update={"reranker": "cross-encoder"}), llm)


# ---------------------------------------------------------------
# Query transformations
# ---------------------------------------------------------------
class CountingLLM(FakeListChatModel):
    """A fake LLM that also counts how often it is called."""

    calls: int = 0

    def _call(self, *args, **kwargs):
        self.calls += 1
        return super()._call(*args, **kwargs)


def test_lines_strips_list_markers():
    assert lines("1. first\n- second\n\n  3) third ") == ["first", "second", "third"]


def test_none_and_first_question_rewrite_cost_no_llm_call():
    llm = CountingLLM(responses=["unused"])
    assert transform_query(llm, "How much leave?", None, "none") == ("How much leave?",
                                                                     ["How much leave?"])
    assert transform_query(llm, "How much leave?", [], "rewrite")[1] == ["How much leave?"]
    assert llm.calls == 0


def test_rewrite_makes_follow_ups_standalone():
    llm = FakeListChatModel(responses=["Can I carry unused paid leave days forward?"])
    history = [HumanMessage("How many leave days do I get?"), AIMessage("24 days [1].")]
    standalone, queries = transform_query(llm, "Can I carry them forward?", history, "rewrite")
    assert standalone == queries[0] == "Can I carry unused paid leave days forward?"


def test_multi_query_keeps_the_original_and_removes_duplicates():
    llm = FakeListChatModel(responses=["How many vacation days?\nhow much pto do i get?\n"
                                       "Annual paid leave allowance?\nTime off per year?"])
    _, queries = transform_query(llm, "How much PTO do I get?", None, "multi-query")
    assert queries[0] == "How much PTO do I get?"
    assert len(queries) == 4  # capped, and the duplicate of the question was dropped


def test_hyde_searches_with_a_made_up_answer_too():
    llm = FakeListChatModel(responses=["Employees receive 25 days of annual leave."])
    _, queries = transform_query(llm, "How much leave?", None, "hyde")
    assert queries == ["How much leave?", "Employees receive 25 days of annual leave."]


def test_decompose_splits_a_multi_part_question():
    llm = FakeListChatModel(responses=["What is the laptop replacement policy?\n"
                                       "Who do I contact if my laptop is stolen?"])
    _, queries = transform_query(llm, "Laptop policy and who to call if stolen?", None,
                                 "decompose")
    assert len(queries) == 2


def test_unknown_transform_is_rejected():
    with pytest.raises(ValueError, match="Unknown query transform"):
        transform_query(FakeListChatModel(responses=["x"]), "q", None, "magic")


# ---------------------------------------------------------------
# The full graph
# ---------------------------------------------------------------
def test_graph_has_the_new_steps():
    store = InMemoryVectorStore(EMBEDDINGS)
    graph = build_graph(FakeListChatModel(responses=["x"]), HybridRetriever(vector_store=store))
    assert {"transform", "retrieve", "rerank"} <= set(graph.get_graph().nodes)


def test_full_pipeline_transform_retrieve_rerank_generate(sample_store, settings):
    llm = FakeListChatModel(responses=[
        "documents",                                     # route
        "How many paid leave days?\nAnnual vacation?",   # transform: multi-query
        "1: 3\n2: 9\n3: 1",                              # rerank
        "You get 24 days of paid leave [1].",            # generate
    ])
    settings = settings.model_copy(update={
        "query_transform": "multi-query", "reranker": "llm", "top_k": 2, "fetch_k": 5,
    })
    result = graph_from_store(sample_store, llm, settings).invoke(
        {"question": "How much PTO do I get?", "history": []}
    )
    assert result["queries"] == ["How much PTO do I get?", "How many paid leave days?",
                                 "Annual vacation?"]
    assert len(result["documents"]) == 2
    assert result["documents"][0].metadata["rerank_score"] == 9
    assert result["answer"] == "You get 24 days of paid leave [1]."


# ---------------------------------------------------------------
# Parent documents and contextual chunks
# ---------------------------------------------------------------
def small_handbook_chunks() -> list[Document]:
    docs = load_path(SAMPLE / "northwind_employee_handbook.md")
    return split_documents(docs, chunk_size=120, chunk_overlap=30, strategy="markdown")


def test_parent_expansion_returns_the_whole_section_once():
    chunks = small_handbook_chunks()
    store = InMemoryVectorStore(EMBEDDINGS)
    store.add_documents(chunks)
    section = [c for c in chunks if c.metadata.get("section", "").endswith("Paid Leave")]
    assert len(section) > 1  # small chunks: the section was cut into several

    parents = ParentExpander(Corpus(store)).expand([section[0], section[-1]])
    assert len(parents) == 1  # two hits from one section → one parent
    text = parents[0].page_content
    assert section[0].page_content in text and section[-1].page_content in text
    assert text.count("24 days of paid leave") == 1  # the overlap was not repeated
    assert parents[0].metadata["parent"] is True


def test_chunks_without_a_section_stay_as_they_are():
    row = doc("Berlin office", source="offices.csv", row=3)
    store = InMemoryVectorStore(EMBEDDINGS)
    store.add_documents([row])
    assert ParentExpander(Corpus(store)).expand([row]) == [row]


def test_header_context_names_the_document_and_section():
    chunk = doc("Up to 5 unused days can be carried over.", title="Employee Handbook",
                section="Leave Policy > Paid Leave")
    [contextual] = add_headers([chunk])
    assert contextual.page_content.startswith("Employee Handbook › Leave Policy > Paid Leave\n\n")
    assert contextual.page_content.endswith(chunk.page_content)
    assert contextual.metadata["context"] == "Employee Handbook › Leave Policy > Paid Leave\n\n"


def test_llm_context_is_written_per_chunk():
    chunks = [doc("Up to 5 days carry over."), doc("Sick leave is 12 days.")]
    llm = FakeListChatModel(responses=["About paid leave carry-over.", "About sick leave."])
    result = add_llm_context(chunks, [doc("The whole handbook...")], llm)
    assert [c.page_content.split("\n\n")[0] for c in result] == [
        "About paid leave carry-over.", "About sick leave."]


def test_ingest_with_header_context_and_parents_strip_it_again(settings):
    settings = settings.model_copy(update={"contextual_chunks": "headers", "chunk_size": 120,
                                           "chunk_overlap": 30})
    store = InMemoryVectorStore(EMBEDDINGS)
    ingest(SAMPLE / "northwind_employee_handbook.md", store, settings)
    stored = [r["text"] for r in store.store.values()]
    # Markdown files have no title, so the header starts with the file name.
    assert all(text.startswith("northwind_employee_handbook.md › ") for text in stored)

    hit = next(Document(page_content=r["text"], metadata=r["metadata"])
               for r in store.store.values()
               if r["metadata"].get("section", "").endswith("Paid Leave"))
    [parent] = ParentExpander(Corpus(store)).expand([hit])
    assert "northwind_employee_handbook.md › " not in parent.page_content


# ---------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------
def test_every_expected_answer_is_in_the_sample_documents():
    text = " ".join(" ".join(d.page_content.split()) for d in load_path(SAMPLE)).lower()
    questions = json.loads((ROOT / "data" / "eval" / "retrieval_questions.json").read_text("utf-8"))
    missing = [q["expect"] for q in questions if " ".join(q["expect"].split()).lower() not in text]
    assert missing == []


def test_experiment_scores_keyword_search():
    sys.path.insert(0, str(ROOT / "scripts"))
    from compare_retrieval import run_keywords

    chunks = [doc("MFA is mandatory."), doc("Paid leave is 24 days.")]
    questions = [{"question": "Is MFA required?", "expect": "MFA is mandatory"},
                 {"question": "What is PTO?", "expect": "Paid leave"}]
    assert run_keywords(chunks, questions, top_k=1) == {"hit_rate": 0.5, "mrr": 0.5}
