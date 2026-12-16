"""
The metrics. Plain Python, no LLM: free, fast, and the same every run.

Retrieval: did the search find the chunk with the answer?  (needs `evidence`)
    hit rate     share of questions where a final chunk contains the evidence
    recall@k     share of the evidence items found in the final k chunks
                 (it differs from hit rate on questions with 2+ items: "meal AND hotel")
    MRR          mean reciprocal rank: 1 if the evidence is in the 1st chunk, 1/2 if
                 in the 2nd... rewards putting the answer FIRST
    candidate recall  recall@k over everything the search returned, BEFORE the reranker:
                 low here = the search missed it; high here but low recall@k = the
                 reranker threw it away. Two numbers tell you WHICH step to fix.

Generation: is the answer right?
    answer correct    answerable questions: answered, with every fact in `facts`
    refusal accuracy  unanswerable questions: the model said "I don't know"
    citations         share of quoted citations really found in the cited chunk (Section 5)
    route accuracy    the router picked the expected route (Section 9)
    latency p50/p95   seconds per question: the median, and the slow tail

The judge (evals/judge.py) adds faithfulness, answer relevance and correctness.
"""

import math
import re
from statistics import mean

from evals.dataset import Example

# Higher is better for every metric, except these:
LOWER_IS_BETTER = {"latency_p50", "latency_p95"}


def normalize(text: str) -> str:
    """Lowercase, one space between words, no thousands commas: "5,000  USD" → "5000 usd"."""
    return " ".join(text.lower().replace(",", "").split())


def contains(item: str | list[str], text: str) -> bool:
    """Is the evidence item in the text? A list = every part, in the same text."""
    parts = [item] if isinstance(item, str) else item
    return all(normalize(part) in normalize(text) for part in parts)


def evidence_scores(evidence: list, chunks: list[str]) -> dict:
    """hit, recall and reciprocal rank of the evidence in a ranked list of chunk texts."""
    found = [any(contains(item, chunk) for chunk in chunks) for item in evidence]
    ranks = [rank for rank, chunk in enumerate(chunks, start=1)
             if any(contains(item, chunk) for item in evidence)]
    return {
        "hit": float(any(found)),
        "recall": sum(found) / len(evidence),
        "rr": 1 / ranks[0] if ranks else 0.0,
    }


def has_fact(fact: str, answer: str) -> bool:
    """Is the fact in the answer as a whole word? "6" must not match "16" or "2026"."""
    pattern = r"(?<![\w.])" + re.escape(normalize(fact)) + r"(?!\w)"
    return re.search(pattern, normalize(answer)) is not None


def facts_found(facts: list[str], answer: str) -> float:
    """Share of the expected facts that appear in the answer."""
    if not facts:
        return 1.0
    return sum(has_fact(fact, answer) for fact in facts) / len(facts)


def score_example(example: Example, result: dict) -> dict:
    """One question's metrics, from what the pipeline returned (see evals/run.py: `result`).

    A metric that doesn't apply is None (no evidence → no retrieval metrics; a chat
    question has no citations...), and None is left out of the averages."""
    row: dict = {"id": example.id, "kind": example.kind}
    if result.get("error"):
        return row | {"error": result["error"], "answer_correct": 0.0}

    if result.get("route") != "agent":  # the agent picks tools, not one route
        row["route_ok"] = float(result.get("route") == example.route)
    if example.evidence:
        contexts = evidence_scores(example.evidence, result.get("contexts", []))
        candidates = evidence_scores(example.evidence, result.get("candidates", []))
        row |= {"hit": contexts["hit"], "recall": contexts["recall"], "rr": contexts["rr"],
                "candidate_recall": candidates["recall"]}

    said_yes = result.get("answerable", True)
    if example.answerable and example.route != "chat":
        row["facts"] = facts_found(example.facts, result.get("answer", ""))
        row["answer_correct"] = float(said_yes and row["facts"] == 1.0)
    elif not example.answerable:
        row["refused"] = float(not said_yes)

    checked = [c["verified"] for c in result.get("citations", []) if c.get("verified") is not None]
    if checked:
        row["citations"] = sum(checked) / len(checked)
    row["seconds"] = result.get("seconds")
    return row


def percentile(values: list[float], p: float) -> float:
    """The p-th percentile (nearest rank): p=50 → median, p=95 → the slow tail."""
    ordered = sorted(values)
    return ordered[max(0, math.ceil(p / 100 * len(ordered)) - 1)]


def summarize(rows: list[dict]) -> dict:
    """Average each per-question metric over the questions it applies to."""

    def average(key: str) -> float | None:
        values = [row[key] for row in rows if row.get(key) is not None]
        return round(mean(values), 4) if values else None

    seconds = [row["seconds"] for row in rows if row.get("seconds") is not None]
    summary = {
        "hit_rate": average("hit"),
        "recall": average("recall"),
        "mrr": average("rr"),
        "candidate_recall": average("candidate_recall"),
        "answer_correct": average("answer_correct"),
        "refusal_accuracy": average("refused"),
        "citations": average("citations"),
        "route_accuracy": average("route_ok"),
        "faithfulness": average("faithfulness"),
        "answer_relevance": average("answer_relevance"),
        "correctness": average("correctness"),
        "latency_p50": round(percentile(seconds, 50), 2) if seconds else None,
        "latency_p95": round(percentile(seconds, 95), 2) if seconds else None,
        # Section 15: what a question costs (the full mode only)
        "cost_per_question": round(average("cost_usd"), 6) if average("cost_usd") else None,
        "tokens_per_question": round(average("tokens")) if average("tokens") else None,
        "questions": len(rows),
        "errors": sum(1 for row in rows if row.get("error")),
    }
    return {key: value for key, value in summary.items() if value is not None}


def compare(current: dict, previous: dict) -> list[tuple[str, float, float, float]]:
    """(metric, previous, current, change) for every metric both runs have."""
    return [(key, previous[key], current[key], current[key] - previous[key])
            for key in current if key in previous and key not in ("questions", "errors")]


def gate(current: dict, baseline: dict) -> list[str]:
    """The CI check. Returns the failures (empty = pass).

    baseline = {"floors": {metric: minimum}, "metrics": {metric: last accepted value},
                "tolerance": {metric: allowed drop}}
      floors     an absolute bar the team agreed on ("hit rate never below 0.80")
      metrics    the last accepted run: a drop bigger than the tolerance fails, even
                 above the floor (that's a regression someone should look at)
    """
    failures = []
    for key, floor in baseline.get("floors", {}).items():
        if key not in current:
            continue  # not measured in this run (e.g. --free has no answers)
        worse = current[key] > floor if key in LOWER_IS_BETTER else current[key] < floor
        if worse:
            failures.append(f"{key} = {current[key]:.2f}, floor {floor:.2f}")
    previous = baseline.get("metrics") or {}
    for key, allowed in baseline.get("tolerance", {}).items():
        if key not in current or key not in previous:
            continue
        drop = current[key] - previous[key] if key in LOWER_IS_BETTER else \
            previous[key] - current[key]
        if drop > allowed + 1e-9:
            failures.append(f"{key} = {current[key]:.2f}, was {previous[key]:.2f} "
                            f"(allowed drop {allowed:.2f})")
    return failures
