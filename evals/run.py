"""
Run the golden dataset through DocuMind, score it, and (in CI) block a drop in quality.

    uv run python -m evals.run --free             # retrieval only, BM25: free, no API key
    uv run python -m evals.run                    # the real pipeline + the LLM judge
    uv run python -m evals.run --no-judge         # the real pipeline, free metrics only
    uv run python -m evals.run --set reranker=none --set top_k=6    # measure a change
    uv run python -m evals.run --only leave-days wfh --show         # a few questions, verbose
    uv run python -m evals.run --gate             # exit code 1 if quality dropped (CI)
    uv run python -m evals.run --save-baseline    # accept this run as the new baseline
    uv run python -m evals.run --compare evals/reports/A.json evals/reports/B.json

Every run writes evals/reports/<time>-<mode>.json: the settings, the summary and every
question's answer and scores. Two reports + --compare = "what did my change do?".

Two modes, because a gate you can't afford to run won't be run:
  free   chunks data/sample and searches it with BM25 keywords. No embeddings, no LLM:
         runs on every pull request, even from a fork with no secrets.
  full   ingests data/sample like the app does (embeddings, image descriptions), builds
         the graph from .env, asks every question, and judges the answers. About 5 LLM
         calls per question: a few cents with gpt-4o-mini.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from app.config import ROOT, Settings, get_settings
from evals.dataset import DEFAULT_DATASET, Example, load_dataset
from evals.metrics import compare, gate, score_example, summarize

SAMPLE = ROOT / "data" / "sample"
REPORTS = ROOT / "evals" / "reports"
BASELINE = ROOT / "evals" / "baseline.json"
CANDIDATES = 20  # free mode: how many BM25 results count as "candidates"

# The settings that change the results: saved in every report, so you know what ran.
SNAPSHOT = ["llm_model", "embedding_model", "chunk_strategy", "chunk_size", "chunk_overlap",
            "pdf_parser", "image_descriptions", "contextual_chunks", "retrieval_mode",
            "top_k", "query_transform", "reranker", "parent_context", "rag_prompt_version",
            "orchestration", "grade_documents", "judge_model",
            "model_routing", "strong_model", "context_token_budget", "max_answer_tokens"]  # 15
RETRIEVAL = ("id", "kind", "hit", "recall", "rr", "candidate_recall")


# ---------------------------------------------------------------
# Running the questions
# ---------------------------------------------------------------
def applies(example: Example, settings: Settings, mode: str) -> bool:
    """Free mode can only search the documents; image questions need image descriptions."""
    if example.needs == "image_descriptions" and (
            mode == "free" or settings.image_descriptions == "off"):
        return False
    return mode == "full" or (example.route == "documents" and bool(example.evidence))


def run_free(examples: list[Example], settings: Settings) -> list[dict]:
    """Keyword search over the sample documents: the retrieval metrics, for free."""
    from app.ingestion.pipeline import chunk_path
    from app.retrieval.hybrid import BM25

    bm25 = BM25(chunk_path(SAMPLE, settings))
    rows = []
    for example in examples:
        found = [doc.page_content for doc in bm25.search(example.question, CANDIDATES)]
        result = {"candidates": found, "contexts": found[:settings.top_k],
                  "route": example.route}
        row = score_example(example, result)
        rows.append({key: row[key] for key in RETRIEVAL if key in row})
    return rows


def ask(graph, question: str, prices=None) -> tuple[dict, list]:
    """One question through the graph. Returns (result, the passages it answered from).

    stream_mode=["updates", "values"] gives both what each node returned (we keep what
    "retrieve" found: the candidates, BEFORE the reranker) and the final state.
    Section 15: a UsageTracker measures each step's time, the tokens and the cost."""
    from app.usage import UsageTracker

    start, tracker = time.perf_counter(), UsageTracker()
    candidates, state = None, {}
    for mode, chunk in graph.stream({"question": question, "history": []},
                                    {"callbacks": [tracker]},
                                    stream_mode=["updates", "values"]):
        if mode == "updates" and candidates is None and "retrieve" in chunk:
            candidates = (chunk["retrieve"] or {}).get("documents", [])
        elif mode == "values":
            state = chunk
    documents = state.get("documents", []) if state.get("route") != "chat" else []
    result = {
        "route": state.get("route"),
        "answer": state.get("answer", ""),
        "answerable": state.get("answerable", True),
        "citations": [{"source": c.get("source"), "quote": c.get("quote"),
                       "verified": c.get("verified")} for c in state.get("citations", [])],
        "candidates": [d.page_content for d in (candidates or documents)],
        "contexts": [d.page_content for d in documents],
        "sql": state.get("sql"),
        "seconds": round(time.perf_counter() - start, 2),
    }
    usage = tracker.summary(prices)  # Section 15
    result |= {"cost_usd": usage.cost_usd, "tokens": usage.input_tokens + usage.output_tokens,
               "model_calls": usage.calls, "steps": {n: round(ms) for n, ms in
                                                     usage.node_ms().items()},
               "model": state.get("model")}
    return result, documents


def run_full(examples: list[Example], settings: Settings, judge: bool, show: bool) -> list[dict]:
    """The real pipeline, built from settings, on a fresh in-memory copy of data/sample."""
    from langchain_core.vectorstores import InMemoryVectorStore

    from app.graph.builder import graph_from_store
    from app.ingestion.pipeline import ingest
    from app.providers.embeddings import get_embeddings
    from app.providers.llm import get_llm
    from app.tools.database import SqlDatabase
    from app.usage import price_table
    from evals.judge import judge_answer

    # The eval measures answer quality, not access control (tests/test_tenancy.py does
    # that): with AUTH=on the search would refuse to run without a user's scope.
    # Section 15: and with no answer cache. A cached answer would measure the cache.
    settings = settings.model_copy(update={"auth": "off", "cache": "off"})
    llm = get_llm(settings)
    judge_llm = get_llm(settings, settings.judge_model or None) if judge else None
    store = InMemoryVectorStore(get_embeddings(settings))
    print(f"Ingesting {shown(SAMPLE)} ...", flush=True)
    chunks = ingest(SAMPLE, store, settings, llm)
    if (database := SqlDatabase.from_settings(settings)) is not None:
        database.ensure()
    graph = graph_from_store(store, llm, settings)
    prices = price_table(settings.model_prices)
    print(f"{chunks} chunks. Asking {len(examples)} questions"
          f"{' and judging the answers' if judge else ''}.\n", flush=True)

    rows = []
    for number, example in enumerate(examples, start=1):
        try:
            result, documents = ask(graph, example.question, prices)
        except Exception as error:  # noqa: BLE001 - one failure shouldn't stop the run
            result, documents = {"error": f"{type(error).__name__}: {error}"[:300]}, []
        row = score_example(example, result)
        if judge_llm is not None:
            row |= judge_answer(judge_llm, example, result, documents)
        row |= {"question": example.question, "route": result.get("route"),
                "answer": result.get("answer", ""), "sql": result.get("sql"),
                "contexts": result.get("contexts", []),  # for evals/ragas_eval.py
                "seconds": result.get("seconds"), "cost_usd": result.get("cost_usd"),
                "tokens": result.get("tokens"), "steps": result.get("steps"),
                "model": result.get("model")}  # Section 15
        rows.append(row)
        print(f"  {number:>2}/{len(examples)} {mark(row)} {example.id}", flush=True)
        if show:
            print(f"       Q: {example.question}\n       A: {row['answer'][:400]}\n")
    return rows


def shown(path: Path) -> str:
    """A path to print: relative to the repo when it's inside it."""
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def mark(row: dict) -> str:
    """✓ when every check on this question passed, ✗ otherwise."""
    checks = [row.get(k) for k in ("hit", "answer_correct", "refused", "route_ok")]
    return "✗" if row.get("error") or any(v == 0 for v in checks if v is not None) else "✓"


# ---------------------------------------------------------------
# Reports and the baseline
# ---------------------------------------------------------------
def save_report(mode: str, dataset: Path, settings: Settings, summary: dict,
                rows: list[dict]) -> Path:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"{datetime.now():%Y%m%d-%H%M%S}-{mode}.json"
    report = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "mode": mode,
        "dataset": dataset.name,
        "settings": {k: getattr(settings, k) for k in SNAPSHOT if hasattr(settings, k)},
        "summary": summary,
        "rows": rows,
    }
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def load_baseline(mode: str) -> dict:
    if not BASELINE.exists():
        return {}
    return json.loads(BASELINE.read_text(encoding="utf-8")).get(mode, {})


def save_baseline(mode: str, summary: dict, dataset: Path) -> None:
    """Keep the floors and tolerances (people choose those); replace the measured metrics."""
    data = json.loads(BASELINE.read_text(encoding="utf-8")) if BASELINE.exists() else {}
    section = data.setdefault(mode, {})
    section["dataset"] = dataset.name
    section["metrics"] = {k: v for k, v in summary.items() if k not in ("questions", "errors")}
    section["saved"] = datetime.now().isoformat(timespec="seconds")
    BASELINE.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8", newline="\n")


def print_summary(summary: dict, baseline: dict) -> None:
    previous = baseline.get("metrics") or {}
    changes = {key: change for key, _, _, change in compare(summary, previous)}
    print(f"\n{'metric':<19} {'value':>8} {'baseline':>9} {'change':>9}")
    for key, value in summary.items():
        if key in ("questions", "errors"):
            continue
        digits = 5 if key == "cost_per_question" else 0 if key == "tokens_per_question" else 2
        before = f"{previous[key]:.{digits}f}" if key in previous else "–"
        change = f"{changes[key]:+.{digits}f}" if key in changes else ""
        print(f"{key:<19} {value:>8.{digits}f} {before:>9} {change:>9}")
    print(f"\n{summary['questions']} questions, {summary['errors']} errors")


def print_failures(rows: list[dict]) -> None:
    failed = [row for row in rows if mark(row) == "✗"]
    if not failed:
        return
    print(f"\nQuestions to look at ({len(failed)}):")
    for row in failed:
        why = [name for key, name in (("hit", "evidence not retrieved"),
                                      ("answer_correct", "facts missing"),
                                      ("refused", "answered an unanswerable question"),
                                      ("route_ok", "wrong route")) if row.get(key) == 0]
        print(f"  {row['id']:<22} {row.get('error') or ', '.join(why)}")


def compare_reports(a: Path, b: Path) -> None:
    first, second = (json.loads(p.read_text(encoding="utf-8")) for p in (a, b))
    print(f"{'metric':<18} {a.stem[:15]:>15} {b.stem[:15]:>15} {'change':>8}")
    for key, before, after, change in compare(second["summary"], first["summary"]):
        print(f"{key:<18} {before:>15.2f} {after:>15.2f} {change:>+8.2f}")
    changed = {k: (first["settings"].get(k), v) for k, v in second["settings"].items()
               if first["settings"].get(k) != v}
    for key, (old, new) in changed.items():
        print(f"  setting {key}: {old} → {new}")


def parse_overrides(pairs: list[str]) -> dict:
    """--set top_k=6 --set reranker=none → {"top_k": "6", "reranker": "none"}."""
    overrides = {}
    for pair in pairs:
        key, sep, value = pair.partition("=")
        if not sep or key not in Settings.model_fields:
            raise SystemExit(f"--set {pair}: expected SETTING=VALUE with a setting from "
                             f"app/config.py (lowercase, e.g. top_k=6)")
        overrides[key] = value
    return overrides


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--free", action="store_true", help="BM25 retrieval only, no API key")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    parser.add_argument("--set", action="append", default=[], metavar="SETTING=VALUE")
    parser.add_argument("--only", nargs="+", metavar="ID", help="run only these questions")
    parser.add_argument("--show", action="store_true", help="print every answer")
    parser.add_argument("--gate", action="store_true", help="exit 1 below the baseline")
    parser.add_argument("--save-baseline", action="store_true")
    parser.add_argument("--compare", nargs=2, type=Path, metavar="REPORT")
    args = parser.parse_args(argv)

    if args.compare:
        compare_reports(*args.compare)
        return 0
    overrides = parse_overrides(args.set)
    settings = Settings(**overrides) if overrides else get_settings()
    mode = "free" if args.free else "full"
    key = settings.openrouter_api_key
    if mode == "full" and (key is None or not key.get_secret_value().strip()):
        print("The full evaluation needs OPENROUTER_API_KEY in .env (it asks the LLM).\n"
              "Free alternative: uv run python -m evals.run --free")
        return 2

    examples = [e for e in load_dataset(args.dataset) if applies(e, settings, mode)]
    if args.only:
        examples = [e for e in examples if e.id in args.only]
    print(f"{args.dataset.name} · {mode} · {len(examples)} questions")
    if mode == "free":
        rows = run_free(examples, settings)
    else:
        rows = run_full(examples, settings, judge=not args.no_judge, show=args.show)

    summary = summarize(rows)
    baseline = load_baseline(mode)
    print_summary(summary, baseline)
    print_failures(rows)
    report = save_report(mode, args.dataset, settings, summary, rows)
    print(f"\nReport: {shown(report)}")

    if args.save_baseline:
        save_baseline(mode, summary, args.dataset)
        print(f"Saved as the {mode} baseline in {shown(BASELINE)}")
    if args.gate:
        failures = gate(summary, baseline)
        if failures:
            print("\nGATE FAILED: quality dropped below the baseline")
            for failure in failures:
                print(f"  ✗ {failure}")
            return 1
        print("\nGate passed ✓")
    return 0


if __name__ == "__main__":
    sys.exit(main())
