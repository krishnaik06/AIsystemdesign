"""
Draft new golden questions from the documents: synthetic Q&A, for a human to review.

    uv run python -m evals.synthetic        # 10 chunks → evals/datasets/candidates.jsonl
    uv run python -m evals.synthetic --chunks 30 --per-chunk 2 --seed 7

Writing 30 good questions by hand takes an afternoon; an LLM drafts 30 in a minute.
But a generated question is only a CANDIDATE:
  - the quote must be found, exactly, in the chunk it came from (checked here:
    a quote that isn't there means the model invented it → dropped)
  - a person reads every candidate, fixes or deletes it, adds `facts`, and copies the
    good ones into the next version of the set (golden.v2.jsonl)
  - generated questions tend to copy the document's words, which makes retrieval look
    better than it is. The prompt asks for everyday words; still check.

Never let the same model write the questions AND judge the answers unreviewed:
it would be grading its own homework.
"""

import argparse
import random
import sys
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel

from app.config import ROOT, get_settings
from app.ingestion.metadata import source_label
from evals.dataset import DATASETS, Example, save_dataset
from evals.judge import ask_judge
from evals.metrics import normalize

OUTPUT = DATASETS / "candidates.jsonl"
MIN_CHARS = 200  # chunks shorter than this rarely hold a full answer


class Draft(BaseModel):
    question: str
    answer: str
    quote: str


class Drafts(BaseModel):
    items: list[Draft]


def pick_chunks(chunks: list[Document], count: int, seed: int) -> list[Document]:
    """A random but repeatable sample (same seed → same chunks), skipping tiny chunks."""
    usable = [c for c in chunks if len(c.page_content) >= MIN_CHARS]
    return random.Random(seed).sample(usable, min(count, len(usable)))


def slug(text: str, taken: set[str]) -> str:
    words = [w for w in "".join(c if c.isalnum() else " " for c in text.lower()).split()][:5]
    base, n = "syn-" + "-".join(words), 1
    while (candidate := base if n == 1 else f"{base}-{n}") in taken:
        n += 1
    taken.add(candidate)
    return candidate


def draft_questions(llm: BaseChatModel, chunks: list[Document], per_chunk: int = 1
                    ) -> tuple[list[Example], int]:
    """Ask for questions chunk by chunk. Returns (kept examples, number dropped)."""
    kept, dropped, taken = [], 0, set()
    for chunk in chunks:
        drafts = ask_judge(llm, "synthetic_qa", Drafts, count=per_chunk,
                           source=source_label(chunk.metadata), passage=chunk.page_content)
        for draft in drafts.items[:per_chunk]:
            if not draft.quote.strip() or normalize(draft.quote) not in normalize(
                    chunk.page_content):
                dropped += 1  # the quote isn't in the chunk: the model made it up
                continue
            kept.append(Example(
                id=slug(draft.question, taken), kind="synthetic", question=draft.question,
                reference=draft.answer, evidence=[draft.quote.strip()],
                sources=[Path(chunk.metadata.get("source", "")).name]))
    return kept, dropped


def main(argv: list[str] | None = None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--chunks", type=int, default=10, help="how many chunks to sample")
    parser.add_argument("--per-chunk", type=int, default=1)
    parser.add_argument("--seed", type=int, default=12)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)

    settings = get_settings()
    key = settings.openrouter_api_key
    if key is None or not key.get_secret_value().strip():
        print("Drafting questions needs OPENROUTER_API_KEY in .env (the LLM writes them).")
        return 2
    from app.ingestion.pipeline import chunk_path
    from app.providers.llm import get_llm

    chunks = pick_chunks(chunk_path(ROOT / "data" / "sample", settings), args.chunks, args.seed)
    examples, dropped = draft_questions(get_llm(settings), chunks, args.per_chunk)
    save_dataset(examples, args.out)
    print(f"{len(examples)} candidates written to {args.out} "
          f"({dropped} dropped: their quote wasn't in the chunk).\n"
          f"Review them, add `facts`, and copy the good ones into a new golden version.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
