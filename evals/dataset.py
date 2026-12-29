"""
The golden dataset: one JSON object per line (JSONL), one question per object.

    {"id": "leave-days", "kind": "fact", "route": "documents",
     "question": "How many days of paid leave do I get per year?",
     "reference": "24 days of paid leave per calendar year.",   ← a good answer, for the judge
     "facts": ["24"],                     ← must appear in the answer (free check)
     "evidence": ["24 days of paid leave"],  ← must appear in a retrieved chunk (free check)
     "sources": ["northwind_employee_handbook.md"]}

`evidence` is what makes retrieval measurable without labelling chunk ids: chunk ids change
whenever the chunking changes, but the text "24 days of paid leave" is in SOME chunk whatever
the chunk size. An item can also be a list: ["Berlin", "73"] = both in the same chunk.

Why JSONL and not one big JSON list? One line per question → a git diff shows exactly which
question was added or changed, and a new version of the set is a new file (golden.v2.jsonl),
like the prompt files.
"""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

DATASETS = Path(__file__).resolve().parent / "datasets"
DEFAULT_DATASET = DATASETS / "golden.v1.jsonl"


class Example(BaseModel):
    """One question of the golden dataset."""

    model_config = ConfigDict(extra="forbid")  # a typo ("evidance") is an error, not ignored

    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str = Field(min_length=3)
    reference: str = ""  # what a good answer says, in words (the judge compares with it)
    kind: str = "fact"  # fact, synonym, exact-term, table, chart, sql, unanswerable, chat...
    route: Literal["documents", "database", "web", "chat"] = "documents"
    answerable: bool = True  # False: the right answer is "I don't know"
    facts: list[str] = []  # strings the answer must contain
    evidence: list[str | list[str]] = []  # strings a retrieved chunk must contain
    sources: list[str] = []  # where the answer is (for people reading the set)
    needs: Literal["image_descriptions"] | None = None  # skipped when that feature is off


def load_dataset(path: str | Path = DEFAULT_DATASET) -> list[Example]:
    """Read and check a JSONL dataset. Errors name the line, so they are easy to fix."""
    path = Path(path)
    examples, seen = [], set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue  # blank lines and // comments are allowed
        try:
            example = Example.model_validate(json.loads(line))
        except (json.JSONDecodeError, ValidationError) as error:
            raise ValueError(f"{path.name}, line {number}: {error}") from error
        if example.id in seen:
            raise ValueError(f"{path.name}, line {number}: duplicate id {example.id!r}")
        if not example.answerable and (example.facts or example.evidence):
            raise ValueError(f"{path.name}, line {number}: an unanswerable question "
                             f"can't have facts or evidence")
        seen.add(example.id)
        examples.append(example)
    return examples


def save_dataset(examples: list[Example], path: str | Path) -> None:
    """Write examples as JSONL (used by evals/synthetic.py for new candidates)."""
    lines = [json.dumps(e.model_dump(exclude_defaults=True), ensure_ascii=False)
             for e in examples]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
