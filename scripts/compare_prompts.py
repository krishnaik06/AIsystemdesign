"""
Experiment: does the answer prompt change the answers? Score every version of
prompts/rag_answer.*.yaml on the same questions.

    uv run python scripts/compare_prompts.py                  # every version
    uv run python scripts/compare_prompts.py --versions v1 v2
    uv run python scripts/compare_prompts.py --show           # print every answer too

It chunks data/sample, then runs the full graph on data/eval/generation_questions.json.
Half the questions CAN'T be answered from the documents (the dress code, the CEO...):
a good RAG answer says "I don't know" instead of making something up.

  answered     answerable questions answered, with the expected facts in the answer
  I don't know unanswerable questions where the model said it couldn't answer
  quotes ✓     cited quotes really found in the passage they cite
  words        average answer length

Needs OPENROUTER_API_KEY: about 3 LLM calls per question, per version (route, rerank,
answer; with no conversation the rewrite costs nothing). A few cents per version.
Retrieval comes from .env, so only the prompt changes between rows.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # make "app" importable when run as a script

from langchain_core.vectorstores import InMemoryVectorStore  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.generation.prompts import versions  # noqa: E402
from app.graph.builder import graph_from_store  # noqa: E402
from app.ingestion.chunker import split_documents  # noqa: E402
from app.ingestion.loaders import load_path  # noqa: E402

QUESTIONS = ROOT / "data" / "eval" / "generation_questions.json"


def normalize(text: str) -> str:
    return " ".join(text.lower().replace(",", "").split())


def score(results: list[dict], questions: list[dict]) -> dict:
    """The four numbers in the table, from the graph's final states."""
    answered = abstained = verified = quoted = words = 0
    for result, q in zip(results, questions, strict=True):
        text = normalize(result["answer"])
        if q["answerable"]:
            facts = all(normalize(fact) in text for fact in q["expect"])
            answered += result.get("answerable", True) and facts
        else:
            abstained += result.get("answerable") is False
        checked = [c for c in result.get("citations", []) if c["verified"] is not None]
        quoted += len(checked)
        verified += sum(c["verified"] for c in checked)
        words += len(result["answer"].split())
    answerable = sum(q["answerable"] for q in questions)
    return {
        "answered": f"{answered}/{answerable}",
        "idk": f"{abstained}/{len(questions) - answerable}",
        "quotes": f"{verified / quoted:.0%}" if quoted else "–",
        "words": f"{words / len(questions):.0f}",
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    available = versions("rag_answer")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--versions", nargs="+", choices=available, default=available)
    parser.add_argument("--show", action="store_true", help="print every answer")
    args = parser.parse_args()

    settings = get_settings()
    key = settings.openrouter_api_key
    if key is None or not key.get_secret_value().strip():
        print("This experiment needs OPENROUTER_API_KEY in .env: it asks the LLM to answer.\n"
              "Free alternative: read the versions with  uv run python -m app.cli prompts")
        return
    from app.providers.embeddings import get_embeddings
    from app.providers.llm import get_llm

    chunks = split_documents(load_path(ROOT / "data" / "sample"), settings.chunk_size,
                             settings.chunk_overlap, settings.chunk_strategy)
    store = InMemoryVectorStore(get_embeddings(settings))
    store.add_documents(chunks)  # embed once, reuse for every version
    llm = get_llm(settings)
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    print(f"{len(chunks)} chunks · {len(questions)} questions · reranker {settings.reranker}\n")

    rows = {}
    for version in args.versions:
        graph = graph_from_store(store, llm, settings.model_copy(
            update={"rag_prompt_version": version}))
        results = [graph.invoke({"question": q["question"], "history": []}) for q in questions]
        rows[version] = score(results, questions)
        if args.show:
            print(f"── rag_answer {version}")
            for q, r in zip(questions, results, strict=True):
                flag = "" if r.get("answerable", True) else "  [not answerable]"
                print(f"Q: {q['question']}{flag}\nA: {r['answer']}\n")

    idk = "I don't know"
    print(f"{'prompt':<8} {'answered':>9} {idk:>12} {'quotes ✓':>9} {'words':>6}")
    for version, s in rows.items():
        print(f"{version:<8} {s['answered']:>9} {s['idk']:>12} {s['quotes']:>9} {s['words']:>6}")


if __name__ == "__main__":
    main()
