"""
Check the model's citations against the passages it was given.

A citation is a claim: "this quote comes from passage 2". The claim is cheap to check:
passage 2 must exist, and the quote must really be in it. A quote that isn't there is a
warning sign: the model may have mixed up passages, or made the "fact" up.
"""

import re

from langchain_core.documents import Document

from app.generation.generator import RagAnswer
from app.ingestion.metadata import source_label


def normalise(text: str) -> str:
    """Compare text loosely: case, spacing, Markdown bold and quote marks don't count."""
    text = re.sub(r"[*_`\"“”‘’]", "", text.lower())
    return re.sub(r"\s+", " ", text).strip(" .")


def quote_in(quote: str, passage: str) -> bool:
    """Is the quote in the passage? "A … B" (words left out) counts if A and B both are."""
    parts = [part for p in re.split(r"\.\.\.|…", quote) if (part := normalise(p))]
    text = normalise(passage)
    return bool(parts) and all(part in text for part in parts)


def check_citations(result: RagAnswer, documents: list[Document]) -> list[dict]:
    """One dict per valid citation: passage, source, quote, verified (True/False/None).

    verified is None when there is no quote to check (a plain-text answer that only
    had [n] markers). Citations of passages that don't exist are dropped.
    """
    checked, seen = [], set()
    for citation in result.citations:
        n, quote = citation.passage, citation.quote.strip()
        if not 1 <= n <= len(documents) or (n, quote) in seen:
            continue  # a passage number that doesn't exist, or a repeat
        seen.add((n, quote))
        document = documents[n - 1]
        verified = quote_in(quote, document.page_content) if quote else None
        checked.append({"passage": n, "source": source_label(document.metadata),
                        "quote": quote, "verified": verified})
    return checked
