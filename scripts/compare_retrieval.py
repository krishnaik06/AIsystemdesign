"""
Experiment: which retrieval technique finds the right chunk most often?

    uv run python scripts/compare_retrieval.py                  # every technique
    uv run python scripts/compare_retrieval.py --only keywords vector hybrid

It chunks data/sample, then asks every question in data/eval/retrieval_questions.json.
The questions are chosen to be HARD for one kind of search: synonyms ("PTO" vs "paid
leave") trip up keyword search; exact terms ("Torstraße 88", "P2") trip up vector search.

  hit rate  share of questions whose answer was in the final top-k chunks (higher is better)
  MRR       mean reciprocal rank: 1.0 if the answer was always the FIRST chunk, 0.5 if second...

"keywords" (BM25 alone) is free. Every other row needs OPENROUTER_API_KEY (embeddings), and the
rerank and multi-query rows also call the LLM once per question.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make "app" importable when run as a script

from langchain_core.documents import Document  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402

from app.config import Settings, get_settings  # noqa: E402
from app.graph.nodes import make_rerank_node, make_retrieve_node, make_transform_node  # noqa: E402
from app.ingestion.chunker import split_documents  # noqa: E402
from app.ingestion.loaders import load_path  # noqa: E402
from app.retrieval.hybrid import BM25  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402
from app.retrieval.retriever import make_retriever  # noqa: E402

QUESTIONS = ROOT / "data" / "eval" / "retrieval_questions.json"

# name → the settings it changes (everything else comes from .env)
TECHNIQUES = {
    "vector": {"retrieval_mode": "vector", "reranker": "none", "query_transform": "none"},
    "hybrid": {"retrieval_mode": "hybrid", "reranker": "none", "query_transform": "none"},
    "hybrid+multi-query": {"retrieval_mode": "hybrid", "reranker": "none",
                           "query_transform": "multi-query"},
    "hybrid+rerank": {"retrieval_mode": "hybrid", "reranker": "llm", "query_transform": "none"},
}


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def score(results: list[list[Document]], questions: list[dict]) -> dict:
    """Hit rate and MRR: was the expected text in the results, and how high?"""
    hits, reciprocal_ranks = 0, 0.0
    for found, q in zip(results, questions, strict=True):
        ranks = [i for i, doc in enumerate(found, start=1)
                 if normalize(q["expect"]) in normalize(doc.page_content)]
        if ranks:
            hits += 1
            reciprocal_ranks += 1 / ranks[0]
    return {"hit_rate": hits / len(questions), "mrr": reciprocal_ranks / len(questions)}


def run_keywords(chunks: list[Document], questions: list[dict], top_k: int) -> dict:
    bm25 = BM25(chunks)
    return score([bm25.search(q["question"], top_k) for q in questions], questions)


def run_technique(store, llm, settings: Settings, questions: list[dict]) -> dict:
    """The same steps the graph runs: transform → retrieve → rerank (no answer generated)."""
    steps = [
        make_transform_node(llm, settings.query_transform),
        make_retrieve_node(make_retriever(store, settings)),
        make_rerank_node(get_reranker(settings, llm), settings.top_k),
    ]
    results = []
    for q in questions:
        state = {"question": q["question"]}
        for step in steps:
            state |= step(state)
        results.append(state["documents"])
    return score(results, questions)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--only", nargs="+", choices=["keywords", *TECHNIQUES],
                        default=["keywords", *TECHNIQUES])
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    args = parser.parse_args()
    settings = settings.model_copy(update={"top_k": args.top_k})

    chunks = split_documents(load_path(ROOT / "data" / "sample"), settings.chunk_size,
                             settings.chunk_overlap, settings.chunk_strategy)
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    print(f"{len(chunks)} chunks · {len(questions)} questions · top-k {args.top_k}\n")
    print(f"{'technique':<20} {'hit rate':>9} {'MRR':>6}")

    if "keywords" in args.only:
        s = run_keywords(chunks, questions, args.top_k)
        print(f"{'keywords (BM25)':<20} {s['hit_rate']:>9.0%} {s['mrr']:>6.2f}")

    key = settings.openrouter_api_key
    if key is None or not key.get_secret_value().strip():
        print("\n(No OPENROUTER_API_KEY: only the free keyword row was run.)")
        return
    from app.providers.embeddings import get_embeddings
    from app.providers.llm import get_llm

    store = InMemoryVectorStore(get_embeddings(settings))
    store.add_documents(chunks)  # embed once, reuse for every technique
    llm = get_llm(settings)
    for name, changes in TECHNIQUES.items():
        if name in args.only:
            s = run_technique(store, llm, settings.model_copy(update=changes), questions)
            print(f"{name:<20} {s['hit_rate']:>9.0%} {s['mrr']:>6.2f}")


if __name__ == "__main__":
    main()
