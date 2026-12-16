"""
Section 16: 👎 answers → candidate golden questions, for a person to review.

    uv run python -m evals.feedback               # the last 30 days → candidates.feedback.jsonl
    uv run python -m evals.feedback --days 7 --all

Section 13's golden set was written by us, from the documents: it tests what WE thought
users would ask. A 👎 is a real question from a real user that DocuMind got wrong. That
makes it the best test case there is, once a person has written what the right answer is.

Each candidate is written with the bad answer and the user's comment above it, as
`//` comments (load_dataset skips them), and an empty `reference`: the reviewer fills it
in, adds `facts`, and copies the good ones into the next golden set (golden.v2.jsonl).
Questions can hold personal data: read them before they go into a file you commit.
"""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.config import get_settings
from app.observability import FeedbackStore
from evals.dataset import DATASETS, Example

OUTPUT = DATASETS / "candidates.feedback.jsonl"


def slug(text: str, taken: set[str]) -> str:
    words = "".join(c if c.isalnum() else " " for c in text.lower()).split()[:5]
    base, n = "fb-" + ("-".join(words) or "question"), 1
    while (candidate := base if n == 1 else f"{base}-{n}") in taken:
        n += 1
    taken.add(candidate)
    return candidate


def candidates(store: FeedbackStore, since: str, everything: bool = False) -> list[str]:
    """The JSONL lines: a // header per answer, then its Example."""
    lines, taken = [], set()
    for answer in store.graded(None if everything else 0, since):
        example = Example(id=slug(answer.question, taken), question=answer.question,
                          kind="feedback", route=answer.route,
                          sources=[s for s in answer.sources.split(",") if s])
        grade = "👍" if answer.score else "👎"
        lines += [f"// {grade} {answer.at} · request {answer.request_id} · {answer.model}",
                  f"// answer: {json.dumps(answer.answer[:400], ensure_ascii=False)}"]
        if answer.comment:
            lines.append(f"// comment: {json.dumps(answer.comment, ensure_ascii=False)}")
        lines.append(json.dumps(example.model_dump(exclude_defaults=True), ensure_ascii=False))
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0].strip())
    parser.add_argument("--days", type=int, default=30, help="how far back (default 30)")
    parser.add_argument("--all", action="store_true", help="👍 too, not only 👎")
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    settings = get_settings()
    store = FeedbackStore.from_settings(settings)
    since = (datetime.now(UTC) - timedelta(days=args.days)).isoformat(timespec="seconds")
    lines = candidates(store, since, args.all)
    counts = store.counts()
    print(f"Feedback in {settings.feedback_db}: {counts['answers']} answers kept · "
          f"{counts['up']} 👍 · {counts['down']} 👎")
    if not lines:
        print("Nothing to export.")
        return
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    n = sum(not line.startswith("//") for line in lines)
    print(f"✍️  {n} candidates → {args.out}\n   Review each one: write the `reference` "
          "and `facts`, then copy the good ones into the next golden set.")


if __name__ == "__main__":
    main()
