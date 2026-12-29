"""
Experiment: which chunking strategy finds the right chunk most often?

    uv run python scripts/compare_chunking.py                 # all strategies, settings from .env
    uv run python scripts/compare_chunking.py --chunk-size 400 --top-k 2

For each strategy it chunks data/sample, then (with an API key) embeds the chunks and asks
every question in data/eval/chunking_questions.json. A question counts as a HIT when one of
the top-k chunks contains the expected text, i.e. the answer was actually retrieved.

  hit rate  share of questions whose answer was in the top-k chunks (higher is better)
  MRR       mean reciprocal rank: 1.0 if the answer was always the FIRST chunk, 0.5 if second...

Without an API key it still prints the chunk statistics (free).
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make "app" importable when run as a script

from langchain_core.documents import Document  # noqa: E402
from langchain_core.embeddings import Embeddings  # noqa: E402
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.ingestion.chunker import STRATEGIES, split_documents  # noqa: E402
from app.ingestion.loaders import load_path  # noqa: E402

QUESTIONS = ROOT / "data" / "eval" / "chunking_questions.json"


def normalize(text: str) -> str:
    return " ".join(text.lower().split())


def chunk_stats(chunks: list[Document]) -> dict:
    sizes = [len(c.page_content) for c in chunks] or [0]
    return {"chunks": len(chunks), "avg_chars": sum(sizes) // len(sizes), "max_chars": max(sizes)}


def evaluate(chunks: list[Document], questions: list[dict], embeddings: Embeddings,
             top_k: int) -> dict:
    """Retrieve top-k chunks for every question; score whether the expected text was found."""
    store = InMemoryVectorStore(embeddings)
    store.add_documents(chunks)
    hits, reciprocal_ranks = 0, 0.0
    for q in questions:
        found = store.similarity_search(q["question"], k=top_k)
        ranks = [i for i, doc in enumerate(found, start=1)
                 if normalize(q["expect"]) in normalize(doc.page_content)]
        if ranks:
            hits += 1
            reciprocal_ranks += 1 / ranks[0]
    return {"hit_rate": hits / len(questions), "mrr": reciprocal_ranks / len(questions)}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    parser.add_argument("--chunk-size", type=int, default=settings.chunk_size)
    parser.add_argument("--chunk-overlap", type=int, default=settings.chunk_overlap)
    parser.add_argument("--top-k", type=int, default=settings.top_k)
    args = parser.parse_args()

    documents = load_path(ROOT / "data" / "sample")
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    key = settings.openrouter_api_key
    embeddings = None
    if key is not None and key.get_secret_value().strip():
        from app.providers.embeddings import get_embeddings

        embeddings = get_embeddings(settings)

    print(f"{len(documents)} documents · {len(questions)} questions · chunk size "
          f"{args.chunk_size} · overlap {args.chunk_overlap} · top-k {args.top_k}\n")
    print(f"{'strategy':<10} {'chunks':>6} {'avg chars':>9} {'max chars':>9} "
          f"{'hit rate':>9} {'MRR':>6}")
    for strategy in args.strategies:
        chunks = split_documents(documents, args.chunk_size, args.chunk_overlap, strategy)
        s = chunk_stats(chunks)
        row = f"{strategy:<10} {s['chunks']:>6} {s['avg_chars']:>9} {s['max_chars']:>9}"
        if embeddings is not None:
            score = evaluate(chunks, questions, embeddings, args.top_k)
            row += f" {score['hit_rate']:>9.0%} {score['mrr']:>6.2f}"
        print(row)
    if embeddings is None:
        print(
            "\n(No OPENROUTER_API_KEY: showing chunk statistics only. "
            "Add a key to score retrieval.)"
        )


if __name__ == "__main__":
    main()
