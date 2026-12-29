"""
Section 15: tune SEMANTIC_CACHE_THRESHOLD on pairs of questions, with the real embeddings.

    uv run python -m evals.cache_eval
    uv run python -m evals.cache_eval --set embedding_model=text-embedding-3-large

evals/datasets/cache_pairs.v1.jsonl holds pairs of questions:

    same: true    paraphrases. One answer fits both: a hit SAVES a call
    same: false   near misses: close in words, different answers. A hit is a WRONG ANSWER

For each threshold it counts both, with and without the key-terms rule (numbers and names
must match: app/cache/answers.py). Pick the lowest threshold with ZERO wrong answers:
a wrong cached answer, given with confidence, is far worse than a slow right one.
Add your own users' questions: the right threshold depends on them.
"""

import argparse
import json
import sys

from app.cache.answers import cosine, key_terms
from app.config import ROOT, Settings, get_settings
from evals.run import parse_overrides

PAIRS = ROOT / "evals" / "datasets" / "cache_pairs.v1.jsonl"
THRESHOLDS = [0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96]


def load_pairs(path=PAIRS) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def score(pairs: list[dict], embeddings) -> list[dict]:
    """Each pair with its cosine similarity and whether the key terms match."""
    texts = sorted({p["a"] for p in pairs} | {p["b"] for p in pairs})
    vectors = dict(zip(texts, embeddings.embed_documents(texts), strict=True))
    return [p | {"similarity": cosine(vectors[p["a"]], vectors[p["b"]]),
                 "terms_match": key_terms(p["a"]) == key_terms(p["b"])} for p in pairs]


def table(scored: list[dict]) -> list[dict]:
    same = [p for p in scored if p["same"]]
    different = [p for p in scored if not p["same"]]
    def hits(pairs, t, terms):
        return sum(1 for p in pairs if p["similarity"] >= t and (p["terms_match"] or not terms))

    return [{"threshold": t, "saved": hits(same, t, True), "same": len(same),
             "wrong": hits(different, t, True), "wrong_without_terms": hits(different, t, False),
             "different": len(different)} for t in THRESHOLDS]


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--set", action="append", default=[], metavar="SETTING=VALUE")
    args = parser.parse_args(argv)
    overrides = parse_overrides(args.set)
    settings = Settings(**overrides) if overrides else get_settings()
    if settings.openrouter_api_key is None:
        print("evals.cache_eval embeds the questions: it needs OPENROUTER_API_KEY.")
        return 2
    from app.providers.embeddings import get_embeddings

    scored = score(load_pairs(), get_embeddings(settings))
    print(f"{settings.embedding_model} · {len(scored)} pairs\n")
    for p in sorted(scored, key=lambda p: -p["similarity"]):
        flag = "same" if p["same"] else "DIFF"
        terms = "" if p["terms_match"] else "  (key terms differ)"
        print(f"  {p['similarity']:.3f} {flag}  {p['a'][:44]:44} ~ {p['b'][:44]}{terms}")

    print(f"\n{'threshold':>9}  {'calls saved':>12}  {'wrong answers':>14}  "
          f"{'wrong, no key-term rule':>24}")
    for r in table(scored):
        print(f"{r['threshold']:9.2f}  {r['saved']:5}/{r['same']:<6}  "
              f"{r['wrong']:7}/{r['different']:<6}  {r['wrong_without_terms']:12}/{r['different']}")
    print(f"\nSEMANTIC_CACHE_THRESHOLD is {settings.semantic_cache_threshold}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
