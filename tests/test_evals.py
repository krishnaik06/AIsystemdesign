"""Section 12: the evaluation harness. Offline: fake models, no API key.

The eval code decides whether a change ships, so it gets tests like any other code:
a bug in a metric is a wrong decision, made with confidence.
"""

import json

import pytest
from langchain_core.documents import Document
from langchain_core.language_models import FakeListChatModel

from app.config import ROOT, Settings
from app.graph.builder import build_graph
from app.ingestion.pipeline import chunk_path
from app.observability.feedback import FeedbackStore
from evals import run as runner
from evals.dataset import DEFAULT_DATASET, Example, load_dataset, save_dataset
from evals.feedback import candidates, slug
from evals.judge import judge_answer
from evals.metrics import (
    contains,
    evidence_scores,
    facts_found,
    gate,
    has_fact,
    percentile,
    score_example,
    summarize,
)
from evals.ragas_eval import to_samples
from evals.synthetic import draft_questions
from tests.fakes import FixedRetriever


def example(**fields) -> Example:
    return Example(**({"id": "q", "question": "How many leave days?"} | fields))


# ---------------------------------------------------------------
# The golden dataset
# ---------------------------------------------------------------
def test_the_golden_dataset_loads_and_covers_every_kind_of_question():
    examples = load_dataset()
    kinds = {e.kind for e in examples}
    assert len(examples) >= 30
    assert {"fact", "synonym", "exact-term", "table", "chart", "sql", "unanswerable",
            "chat"} <= kinds
    assert sum(not e.answerable for e in examples) >= 5  # "I don't know" is tested too
    assert {e.route for e in examples} == {"documents", "database", "chat"}


@pytest.fixture(scope="module")
def sample_chunks():
    # Images are not described here (free), so chart questions are left out below.
    return [c.page_content for c in chunk_path(ROOT / "data" / "sample", Settings())]


@pytest.mark.parametrize("item", [e for e in load_dataset() if e.evidence and not e.needs],
                         ids=lambda e: e.id)
def test_every_evidence_string_is_really_in_one_chunk_of_the_documents(item, sample_chunks):
    # A typo in the evidence would make retrieval look broken when it isn't.
    for evidence in item.evidence:
        assert any(contains(evidence, chunk) for chunk in sample_chunks), evidence


def test_a_bad_line_is_reported_with_its_line_number(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text('{"id": "a", "question": "Fine?"}\n{"id": "b", "questoin": "Typo?"}\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        load_dataset(path)


def test_duplicate_ids_and_unanswerable_questions_with_facts_are_refused(tmp_path):
    path = tmp_path / "set.jsonl"
    path.write_text('{"id": "a", "question": "One?"}\n{"id": "a", "question": "Two?"}\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate id"):
        load_dataset(path)
    path.write_text('{"id": "a", "question": "CEO?", "answerable": false, "facts": ["x"]}\n',
                    encoding="utf-8")
    with pytest.raises(ValueError, match="unanswerable"):
        load_dataset(path)


def test_a_saved_dataset_loads_back_the_same(tmp_path):
    examples = [example(facts=["24"], evidence=["24 days", ["Berlin", "73"]]),
                example(id="r", question="CEO?", answerable=False)]
    save_dataset(examples, tmp_path / "out.jsonl")
    assert load_dataset(tmp_path / "out.jsonl") == examples


# ---------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------
def test_contains_ignores_case_spaces_and_thousands_commas():
    assert contains("monthly limit is 5,000 USD", "The Monthly limit is  5000 usd.")
    assert contains(["Berlin", "73"], "Berlin fell to 73")
    assert not contains(["Berlin", "73"], "Berlin fell to 74")


def test_hit_recall_and_reciprocal_rank():
    chunks = ["about sick leave", "meal allowance is 60 USD", "London | 280"]
    assert evidence_scores(["60 USD"], chunks) == {"hit": 1.0, "recall": 1.0, "rr": 0.5}
    both = evidence_scores(["60 USD", "Paris | 300"], chunks)
    assert both == {"hit": 1.0, "recall": 0.5, "rr": 0.5}  # half the evidence found
    assert evidence_scores(["nowhere"], chunks) == {"hit": 0.0, "recall": 0.0, "rr": 0.0}


def test_a_fact_must_be_a_whole_word():
    assert has_fact("6", "There are 6 people.") and has_fact("5%", "up to 5% of")
    assert not has_fact("6", "16 people") and not has_fact("6", "in 2026")
    assert has_fact("16,922", "People spent 16,922.11 USD")
    assert facts_found(["60", "280"], "60 USD a day") == 0.5


def test_score_example_for_an_answer_a_refusal_and_an_error():
    good = score_example(
        example(facts=["24"], evidence=["24 days"]),
        {"route": "documents", "answer": "You get 24 days.", "answerable": True,
         "candidates": ["x", "24 days of leave"], "contexts": ["24 days of leave"],
         "citations": [{"verified": True}, {"verified": False}, {"verified": None}],
         "seconds": 1.5})
    assert good["hit"] == 1.0 and good["rr"] == 1.0
    assert good["answer_correct"] == 1.0 and good["citations"] == 0.5
    assert good["candidate_recall"] == 1.0 and good["route_ok"] == 1.0

    # Facts present but the model said "not answerable": not a correct answer.
    hedged = score_example(example(facts=["24"]),
                           {"route": "documents", "answer": "24?", "answerable": False})
    assert hedged["answer_correct"] == 0.0

    refused = score_example(example(answerable=False),
                            {"route": "documents", "answer": "I don't know", "answerable": False})
    assert refused["refused"] == 1.0 and "answer_correct" not in refused

    failed = score_example(example(), {"error": "Timeout"})
    assert failed["answer_correct"] == 0.0 and failed["error"] == "Timeout"


def test_summary_averages_only_where_a_metric_applies():
    rows = [{"id": "a", "hit": 1.0, "seconds": 1.0}, {"id": "b", "hit": 0.0, "seconds": 3.0},
            {"id": "c", "refused": 1.0, "seconds": 2.0, "error": "x"}]
    summary = summarize(rows)
    assert summary["hit_rate"] == 0.5 and summary["refusal_accuracy"] == 1.0
    assert summary["latency_p50"] == 2.0 and summary["errors"] == 1
    assert "faithfulness" not in summary  # nothing judged → no number, not a zero
    assert percentile([1, 2, 3, 4, 100], 95) == 100


def test_the_gate_checks_floors_and_drops_from_the_last_accepted_run():
    baseline = {"floors": {"hit_rate": 0.8}, "tolerance": {"mrr": 0.05, "latency_p95": 1.0},
                "metrics": {"mrr": 0.80, "latency_p95": 4.0}}
    assert gate({"hit_rate": 0.9, "mrr": 0.76, "latency_p95": 4.5}, baseline) == []
    failures = gate({"hit_rate": 0.7, "mrr": 0.70, "latency_p95": 6.0}, baseline)
    assert len(failures) == 3  # below the floor, MRR dropped, latency got slower
    assert gate({"mrr": 0.9}, {"floors": {"hit_rate": 0.8}}) == []  # not measured: skipped


# ---------------------------------------------------------------
# LLM-as-judge
# ---------------------------------------------------------------
def test_the_judge_counts_supported_claims_and_rescales_ratings():
    llm = FakeListChatModel(responses=[
        json.dumps({"claims": [{"claim": "24 days", "supported": True},
                               {"claim": "paid in cash", "supported": False}]}),
        json.dumps({"reason": "On point", "score": 5}),
        json.dumps({"reason": "Misses the carry-over", "score": 4}),
    ])
    scores = judge_answer(llm, example(reference="24 days, 5 carry over"),
                          {"answer": "24 days, paid in cash."}, [Document("24 days of leave")])
    assert scores["faithfulness"] == 0.5 and scores["unsupported"] == ["paid in cash"]
    assert scores["answer_relevance"] == 1.0 and scores["correctness"] == 0.75


def test_a_correct_refusal_is_not_judged_and_a_bad_judge_reply_is_a_note():
    llm = FakeListChatModel(responses=["unused"])
    refusal = judge_answer(llm, example(answerable=False),
                           {"answer": "I don't know", "answerable": False}, [])
    assert refusal == {}
    broken = judge_answer(FakeListChatModel(responses=["not json"]), example(),
                          {"answer": "24 days."}, [Document("24 days")])
    assert "judge_error" in broken and "faithfulness" not in broken


# ---------------------------------------------------------------
# The runner
# ---------------------------------------------------------------
class LastFirst:
    """A reranker that keeps only the LAST candidate: candidates ≠ contexts."""

    def rerank(self, question, documents, top_n):
        return documents[::-1][:top_n]


def test_ask_keeps_the_candidates_before_the_reranker_and_the_final_contexts():
    docs = [Document(t, metadata={"source": "handbook.md"}) for t in ("a", "b", "24 days")]
    answer = json.dumps({"answerable": True, "answer": "24 days [1].",
                         "citations": [{"passage": 1, "quote": "24 days"}]})
    llm = FakeListChatModel(responses=["documents", answer])
    graph = build_graph(llm, FixedRetriever(documents=docs), reranker=LastFirst(), top_k=1)
    result, documents = runner.ask(graph, "How many days?")
    assert result["candidates"] == ["a", "b", "24 days"] and result["contexts"] == ["24 days"]
    assert result["route"] == "documents" and result["citations"][0]["verified"] is True
    assert documents[0].page_content == "24 days" and result["seconds"] >= 0


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Reports and the baseline go to a temporary folder, not the repo's."""
    monkeypatch.setattr(runner, "REPORTS", tmp_path / "reports")
    monkeypatch.setattr(runner, "BASELINE", tmp_path / "baseline.json")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    return tmp_path


def test_free_mode_writes_a_report_saves_a_baseline_and_gates(sandbox, capsys):
    assert runner.main(["--free", "--only", "leave-days", "pto-synonym",
                        "--save-baseline"]) == 0
    report = json.loads(next((sandbox / "reports").glob("*-free.json")).read_text("utf-8"))
    assert report["summary"]["questions"] == 2 and report["settings"]["top_k"]
    saved = json.loads((sandbox / "baseline.json").read_text("utf-8"))
    assert saved["free"]["metrics"]["hit_rate"] == report["summary"]["hit_rate"]

    saved["free"]["floors"] = {"hit_rate": 1.01}  # an impossible bar
    (sandbox / "baseline.json").write_text(json.dumps(saved), encoding="utf-8")
    assert runner.main(["--free", "--only", "leave-days", "--gate"]) == 1
    assert "GATE FAILED" in capsys.readouterr().out


def test_free_mode_skips_questions_it_cannot_measure():
    settings = Settings()
    by_id = {e.id: e for e in load_dataset(DEFAULT_DATASET)}
    assert runner.applies(by_id["leave-days"], settings, "free")
    for skipped in ("berlin-headcount", "dress-code", "greeting", "engagement-chart"):
        assert not runner.applies(by_id[skipped], settings, "free")
    assert runner.applies(by_id["engagement-chart"], settings, "full")
    off = settings.model_copy(update={"image_descriptions": "off"})
    assert not runner.applies(by_id["engagement-chart"], off, "full")


def test_full_mode_without_a_key_explains_instead_of_crashing(sandbox, capsys, monkeypatch):
    monkeypatch.setattr(runner, "get_settings", lambda: Settings(openrouter_api_key=""))
    assert runner.main([]) == 2
    assert "--free" in capsys.readouterr().out


def test_set_rejects_settings_that_do_not_exist():
    assert runner.parse_overrides(["top_k=6"]) == {"top_k": "6"}
    with pytest.raises(SystemExit):
        runner.parse_overrides(["topk=6"])


def test_feedback_candidates_are_unique_and_keep_review_context():
    taken = set()
    assert slug("How much leave?", taken) == "fb-how-much-leave"
    assert slug("How much leave?", taken) == "fb-how-much-leave-2"
    assert slug("?!", taken) == "fb-question"

    store = FeedbackStore()
    store.remember(
        request_id="down",
        run_id="run-1",
        user_id="northwind:alice",
        tenant="northwind",
        question="How much leave?",
        answer="The wrong number was 20.",
        route="documents",
        model="model-a",
        sources="handbook.md,policy.pdf",
    )
    store.add("down", 0, 'Wrong year: "2025".')
    store.remember(
        request_id="up",
        run_id="run-2",
        user_id="northwind:alice",
        tenant="northwind",
        question="Where is the office?",
        answer="Seattle.",
        route="documents",
        model="model-a",
        sources="offices.csv",
    )
    store.add("up", 1)

    lines = candidates(store, since="")
    assert len(lines) == 4
    assert lines[0].startswith("// 👎")
    assert '"Wrong year: \\"2025\\"."' in lines[2]
    saved = Example.model_validate_json(lines[3])
    assert saved.question == "How much leave?"
    assert saved.sources == ["handbook.md", "policy.pdf"]
    assert saved.kind == "feedback"


# ---------------------------------------------------------------
# Synthetic questions and RAGAS
# ---------------------------------------------------------------
def test_synthetic_questions_with_an_invented_quote_are_dropped():
    chunk = Document("Employees get 24 days of paid leave per year.",
                     metadata={"source": "data/sample/handbook.md"})
    llm = FakeListChatModel(responses=[json.dumps({"items": [
        {"question": "How much time off do I get?", "answer": "24 days.",
         "quote": "24 days of paid leave"},
        {"question": "Is leave paid in cash?", "answer": "Yes.", "quote": "paid in cash"},
    ]})])
    kept, dropped = draft_questions(llm, [chunk], per_chunk=2)
    assert dropped == 1 and len(kept) == 1
    assert kept[0].kind == "synthetic" and kept[0].evidence == ["24 days of paid leave"]
    assert kept[0].id.startswith("syn-how-much-time") and kept[0].sources == ["handbook.md"]


def test_a_report_becomes_ragas_samples_for_answered_questions_only(tmp_path):
    save_dataset([example(id="a", reference="24 days."),
                  example(id="b", question="CEO?", answerable=False)], tmp_path / "set.jsonl")
    report = {"dataset": "set.jsonl", "rows": [
        {"id": "a", "answer": "24 days [1].", "contexts": ["24 days of leave"]},
        {"id": "b", "answer": "I don't know", "contexts": []},
    ]}
    assert to_samples(report, tmp_path) == [{
        "user_input": "How many leave days?", "retrieved_contexts": ["24 days of leave"],
        "response": "24 days [1].", "reference": "24 days."}]
