"""
Score a saved full report with RAGAS, the popular open-source RAG evaluation library.

    uv run python -m evals.run                  # writes evals/reports/...-full.json
    uv run --with ragas python -m evals.ragas_eval evals/reports/<that file>.json

RAGAS is NOT a project dependency (it's big, and its API changes between versions):
`uv run --with ragas` installs it for this one command. Written against ragas 0.4.

Why use both? Our metrics (evals/metrics.py + evals/judge.py) are small enough to read in
ten minutes, so you know exactly what a number means. RAGAS has many more metrics, tuned
prompts and a community; its numbers are comparable with other teams' write-ups. Run it
on the SAME answers (this reads our report, it doesn't ask again) and compare:

    ours                   RAGAS
    faithfulness        ~  faithfulness          claims supported by the contexts
    answer_relevance    ~  answer_relevancy      (RAGAS: questions generated back from
                                                  the answer, compared by embeddings)
    recall (evidence)   ~  context_recall        (RAGAS: the reference's claims, found
                                                  in the contexts, judged by an LLM)
    correctness         ~  factual_correctness   (RAGAS: claim-level F1 vs the reference)
"""

import argparse
import json
import sys
from pathlib import Path

from evals.dataset import DATASETS, load_dataset


def to_samples(report: dict, dataset_dir: Path = DATASETS) -> list[dict]:
    """Our report rows → RAGAS single-turn samples. Only answered document/database
    questions: RAGAS metrics need retrieved contexts and a reference."""
    examples = {e.id: e for e in load_dataset(dataset_dir / report["dataset"])}
    samples = []
    for row in report["rows"]:
        example = examples.get(row["id"])
        if example is None or not example.answerable or example.route == "chat":
            continue
        if row.get("error") or not row.get("contexts"):
            continue
        samples.append({
            "user_input": example.question,
            "retrieved_contexts": row["contexts"],
            "response": row["answer"],
            "reference": example.reference,
        })
    return samples


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("report", type=Path, help="a report from: python -m evals.run")
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("mode") != "full":
        print("RAGAS needs answers: give it a full report (python -m evals.run, without --free).")
        return 2
    try:
        from ragas import EvaluationDataset, evaluate
        from ragas.embeddings import LangchainEmbeddingsWrapper
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import (
            FactualCorrectness,
            Faithfulness,
            LLMContextRecall,
            ResponseRelevancy,
        )
    except ImportError:
        print("RAGAS isn't installed. Run:  uv run --with ragas python -m evals.ragas_eval ...")
        return 2

    from app.config import get_settings
    from app.providers.embeddings import get_embeddings
    from app.providers.llm import get_llm

    settings = get_settings()
    samples = to_samples(report)
    judge = LangchainLLMWrapper(get_llm(settings, settings.judge_model or None))
    result = evaluate(
        EvaluationDataset.from_list(samples),
        metrics=[Faithfulness(), ResponseRelevancy(), LLMContextRecall(), FactualCorrectness()],
        llm=judge,
        embeddings=LangchainEmbeddingsWrapper(get_embeddings(settings)),
    )
    table = result.to_pandas()
    ours = report["summary"]
    print(f"\n{len(samples)} answered questions from {args.report.name}\n")
    print(f"{'RAGAS metric':<22} {'RAGAS':>6}   ours")
    pairs = [("faithfulness", "faithfulness"), ("answer_relevancy", "answer_relevance"),
             ("context_recall", "recall"), ("factual_correctness", "correctness")]
    for theirs, mine in pairs:
        # Some versions name the column with its options: "factual_correctness(mode=f1)"
        column = next((c for c in table.columns if c.startswith(theirs)), None)
        if column is not None:
            mine_value = f"{ours[mine]:.2f}" if mine in ours else "–"
            print(f"{theirs:<22} {table[column].mean():>6.2f}   {mine_value} ({mine})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
