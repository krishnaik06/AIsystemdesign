"""
Section 15: measure where the time and the money go, then what each optimization buys.

    uv run python -m evals.perf                       # per step: p50, p95, share of the time
    uv run python -m evals.perf --set top_k=6         # the same, with a change
    uv run python -m evals.perf --cache               # each question twice: miss, then hit
    uv run python -m evals.perf --compare-routing     # all cheap · routed · all strong
    uv run python -m evals.perf --compare-routing --judge   # ...with the LLM judge
    uv run python -m evals.perf --ingest data/sample/northwind_employee_handbook.md
                                                      # CONTEXTUAL_CHUNKS=llm: one by one
                                                      # vs batched, and the prompt cache
    uv run python -m evals.perf --concurrent 8        # 8 questions at once: throughput
    uv run python -m evals.perf --limit 6             # fewer questions (cheaper)

The questions are the golden dataset's (evals/datasets/golden.v1.jsonl), asked against a
fresh in-memory copy of data/sample, like evals.run. The answer cache is OFF unless
--cache: it would measure the cache, not the pipeline.

Every report goes to evals/reports/perf-<time>.json (ignored by git).
"""

import argparse
import json
import statistics
import sys
import time
from datetime import datetime

from app.config import ROOT, Settings, get_settings
from evals.dataset import DEFAULT_DATASET, load_dataset
from evals.metrics import percentile, score_example
from evals.run import REPORTS, SAMPLE, applies, ask, parse_overrides


# ---------------------------------------------------------------
# Setup: ingest data/sample once, build a graph per configuration
# ---------------------------------------------------------------
def ingest_sample(settings: Settings):
    from langchain_core.vectorstores import InMemoryVectorStore

    from app.ingestion.pipeline import ingest
    from app.providers.embeddings import get_embeddings
    from app.providers.llm import get_llm
    from app.tools.database import SqlDatabase

    store = InMemoryVectorStore(get_embeddings(settings))
    print(f"Ingesting {SAMPLE.relative_to(ROOT)} ...", flush=True)
    start = time.perf_counter()
    chunks = ingest(SAMPLE, store, settings, get_llm(settings))
    print(f"{chunks} chunks in {time.perf_counter() - start:.1f} s\n", flush=True)
    if (database := SqlDatabase.from_settings(settings)) is not None:
        database.ensure()
    return store


def graph_for(store, settings: Settings):
    from app.graph.builder import graph_from_store
    from app.providers.llm import get_llm

    return graph_from_store(store, get_llm(settings), settings)


def run(graph, examples, settings: Settings, judge_llm=None, label: str = "") -> list[dict]:
    from app.usage import price_table
    from evals.judge import judge_answer

    prices, rows = price_table(settings.model_prices), []
    for number, example in enumerate(examples, start=1):
        try:
            result, documents = ask(graph, example.question, prices)
        except Exception as error:  # noqa: BLE001 - one failure shouldn't stop the run
            result, documents = {"error": f"{type(error).__name__}: {error}"[:200]}, []
        row = score_example(example, result) | {
            key: result.get(key) for key in ("seconds", "cost_usd", "tokens", "model_calls",
                                             "steps", "model", "route")}
        if judge_llm is not None:
            row |= judge_answer(judge_llm, example, result, documents)
        rows.append(row | {"id": example.id})
        cost = f"${row['cost_usd']:.5f}" if row.get("cost_usd") is not None else "error"
        seconds = row.get("seconds") or 0
        print(f"  {label}{number:>2}/{len(examples)} {example.id:24} {seconds:5.2f} s  {cost}"
              f"  {row.get('model') or ''}", flush=True)
    return rows


# ---------------------------------------------------------------
# Reports
# ---------------------------------------------------------------
def step_table(rows: list[dict]) -> list[dict]:
    """Per node: how often it ran, p50 and p95 in ms, and its share of all the time."""
    per_node: dict[str, list[float]] = {}
    for row in rows:
        for node, ms in (row.get("steps") or {}).items():
            per_node.setdefault(node, []).append(ms)
    total = sum(sum(v) for v in per_node.values()) or 1
    table = [{"node": node, "runs": len(ms), "p50_ms": round(percentile(ms, 50)),
              "p95_ms": round(percentile(ms, 95)), "share": sum(ms) / total}
             for node, ms in per_node.items()]
    return sorted(table, key=lambda r: -r["share"])


def totals(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("cost_usd") is not None]
    seconds = [r["seconds"] for r in ok]

    def mean(key):
        values = [r[key] for r in ok if r.get(key) is not None]
        return statistics.mean(values) if values else None

    return {"questions": len(rows), "errors": len(rows) - len(ok),
            "latency_p50": round(percentile(seconds, 50), 2) if seconds else None,
            "latency_p95": round(percentile(seconds, 95), 2) if seconds else None,
            "cost_per_question": mean("cost_usd"), "tokens_per_question": mean("tokens"),
            "model_calls": mean("model_calls"), "answer_correct": mean("answer_correct"),
            "correctness": mean("correctness")}


def print_steps(rows: list[dict]) -> None:
    print(f"\n{'step':14} {'runs':>5} {'p50':>8} {'p95':>8}  share of the time")
    for r in step_table(rows):
        print(f"{r['node']:14} {r['runs']:5} {r['p50_ms']:6} ms {r['p95_ms']:6} ms  "
              f"{r['share']:5.0%} {'█' * round(r['share'] * 40)}")


def print_totals(t: dict) -> None:
    print(f"\n{t['questions']} questions · {t['errors']} errors · latency p50 "
          f"{t['latency_p50']} s · p95 {t['latency_p95']} s")
    if t["cost_per_question"] is not None:
        print(f"cost ${t['cost_per_question']:.5f} per question = "
              f"${t['cost_per_question'] * 1000:.2f} per 1,000 · "
              f"{t['tokens_per_question']:.0f} tokens · {t['model_calls']:.1f} model calls")


def save(name: str, data: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    path = REPORTS / f"perf-{datetime.now():%Y%m%d-%H%M%S}-{name}.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")
    print(f"\nReport: {path.relative_to(ROOT)}")


# ---------------------------------------------------------------
# The experiments
# ---------------------------------------------------------------
def profile(store, examples, settings: Settings) -> None:
    rows = run(graph_for(store, settings), examples, settings)
    print_steps(rows)
    print_totals(totals(rows))
    save("profile", {"settings": settings_shown(settings), "totals": totals(rows),
                     "steps": step_table(rows), "rows": rows})


def cache_effect(store, examples, settings: Settings) -> None:
    settings = settings.model_copy(update={"cache": settings.cache if settings.cache != "off"
                                           else "exact", "cache_db": ":memory:"})
    graph = graph_for(store, settings)
    print(f"First time (CACHE={settings.cache}: each answer is stored)")
    first = run(graph, examples, settings, label="1st ")
    print("\nAgain: the same questions")
    again = run(graph, examples, settings, label="2nd ")
    a, b = totals(first), totals(again)
    hits = sum(1 for r in again if (r.get("model_calls") or 0) == 0)
    print(f"\n{'':10} {'p50':>7} {'p95':>7} {'cost/question':>14}")
    for name, t in (("first", a), ("again", b)):
        print(f"{name:10} {t['latency_p50']:6.2f}s {t['latency_p95']:6.2f}s "
              f"${t['cost_per_question']:13.5f}")
    print(f"\n{hits} of {len(again)} answered from the cache. Not cached: 'I don't know', "
          "the database and the web, and answers with warnings.")
    save("cache", {"first": a, "again": b, "hits": hits, "rows": first + again})


def compare_routing(store, examples, settings: Settings, judge: bool) -> None:
    from app.providers.llm import get_llm
    from app.usage import price_of

    configs = {
        f"all {settings.llm_model}": {"model_routing": "off"},
        "routed": {"model_routing": "rules"},
        f"all {settings.strong_model}": {"model_routing": "off",
                                         "llm_model": settings.strong_model},
    }
    judge_llm = get_llm(settings, settings.judge_model or None) if judge else None
    results = {}
    for name, update in configs.items():
        print(f"\n── {name}")
        config = settings.model_copy(update=update)
        rows = run(graph_for(store, config), examples, config, judge_llm)
        # The same price family: "gpt-4o-2024-08-06" is gpt-4o, "gpt-4o-mini-…" is not
        strong = sum(1 for r in rows if r.get("model")
                     and price_of(r["model"]) == price_of(settings.strong_model))
        results[name] = totals(rows) | {"strong_answers": strong, "rows": rows}

    print(f"\n{'':22} {'correct':>8} {'judge':>6} {'strong':>7} {'p50':>7} {'cost/q':>10} "
          f"{'per 1,000':>10}")
    for name, t in results.items():
        judge_score = f"{t['correctness']:.2f}" if t.get("correctness") is not None else "–"
        print(f"{name:22} {t['answer_correct']:8.2f} {judge_score:>6} "
              f"{t['strong_answers']:4}/{t['questions']:<2} {t['latency_p50']:6.2f}s "
              f"${t['cost_per_question']:9.5f} ${t['cost_per_question'] * 1000:9.2f}")
    save("routing", results)


def concurrency(store, examples, settings: Settings, workers: int) -> None:
    """The same questions one at a time, then `workers` at once: the API's situation,
    where FastAPI runs each request in a worker thread."""
    from concurrent.futures import ThreadPoolExecutor

    graph = graph_for(store, settings)
    results = {}
    for n in (1, workers):
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=n) as pool:
            rows = list(pool.map(lambda e: ask(graph, e.question)[0], examples))
        wall = time.perf_counter() - start
        seconds = [r["seconds"] for r in rows]
        results[n] = {"wall": wall, "per_minute": len(rows) / wall * 60,
                      "p50": percentile(seconds, 50), "p95": percentile(seconds, 95)}
        print(f"  {n:2} at once: {len(rows)} questions in {wall:5.1f} s = "
              f"{results[n]['per_minute']:5.1f} per minute · each: p50 "
              f"{results[n]['p50']:.2f} s, p95 {results[n]['p95']:.2f} s", flush=True)
    save("concurrency", results)


def ingest_batching(path: str, settings: Settings) -> None:
    """CONTEXTUAL_CHUNKS=llm on one file: one call at a time, then MAX_CONCURRENCY at once."""
    from langchain_core.vectorstores import InMemoryVectorStore

    from app.ingestion.pipeline import ingest
    from app.providers.embeddings import get_embeddings
    from app.providers.llm import get_llm
    from app.usage import UsageTracker, price_table

    base = settings.model_copy(update={"contextual_chunks": "llm",
                                       "image_descriptions": "off"})
    print(f"{path}: CONTEXTUAL_CHUNKS=llm, one context call per chunk\n")
    for concurrency in (1, settings.max_concurrency):
        tracker = UsageTracker()
        llm = get_llm(base).with_config(callbacks=[tracker])
        store = InMemoryVectorStore(get_embeddings(base))
        start = time.perf_counter()
        chunks = ingest(path, store, base.model_copy(update={"max_concurrency": concurrency}),
                        llm)
        seconds = time.perf_counter() - start
        usage = tracker.summary(price_table(settings.model_prices))
        share = usage.cached_tokens / usage.input_tokens if usage.input_tokens else 0
        print(f"  MAX_CONCURRENCY={concurrency:<2} {chunks} chunks · {seconds:5.1f} s · "
              f"{usage.calls} calls · {usage.input_tokens:,} input tokens "
              f"({share:.0%} from OpenAI's prompt cache) · ${usage.cost_usd:.4f}")


def settings_shown(settings: Settings) -> dict:
    from evals.run import SNAPSHOT

    return {k: getattr(settings, k) for k in SNAPSHOT if hasattr(settings, k)}


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", action="append", default=[], metavar="SETTING=VALUE")
    parser.add_argument("--limit", type=int, help="ask only the first N questions")
    parser.add_argument("--only", nargs="+", metavar="ID")
    parser.add_argument("--cache", action="store_true", help="each question twice")
    parser.add_argument("--compare-routing", action="store_true")
    parser.add_argument("--judge", action="store_true", help="--compare-routing: LLM judge")
    parser.add_argument("--ingest", metavar="PATH", help="time contextual-chunk ingestion")
    parser.add_argument("--concurrent", type=int, metavar="N", help="N questions at once")
    args = parser.parse_args(argv)

    overrides = parse_overrides(args.set)
    settings = Settings(**overrides) if overrides else get_settings()
    settings = settings.model_copy(update={"auth": "off", "cache": "off"})
    if settings.openrouter_api_key is None:
        print("evals.perf measures the real pipeline: it needs OPENROUTER_API_KEY.")
        return 2
    if args.ingest:
        ingest_batching(args.ingest, settings)
        return 0

    examples = [e for e in load_dataset(DEFAULT_DATASET) if applies(e, settings, "full")]
    if args.only:
        examples = [e for e in examples if e.id in args.only]
    examples = examples[:args.limit] if args.limit else examples
    store = ingest_sample(settings)
    if args.cache:
        cache_effect(store, examples, settings.model_copy(update={"cache": "exact"}))
    elif args.concurrent:
        concurrency(store, examples, settings, args.concurrent)
    elif args.compare_routing:
        compare_routing(store, examples, settings, args.judge)
    else:
        profile(store, examples, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
