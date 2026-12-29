"""
Parent-document retrieval: SEARCH with small chunks, ANSWER with the bigger piece around them.

Small chunks are precise to search (one topic each), but the LLM often needs the
surroundings: the rest of the section, the sentence before. So after reranking we swap
each hit for its "parent": every chunk of the same section (or PDF page), in order.

    hit: "...carried-over days expire on 31 March."      (one chunk)
    parent: the whole "Leave Policy > Paid Leave" section (all its chunks, joined)

CSV rows and chunks without a section or page are kept as they are.
"""

from langchain_core.documents import Document

from app.retrieval.corpus import Corpus
from app.retrieval.hybrid import doc_key

MAX_PARENT_CHARS = 4000  # a parent is cut here, so one huge section can't flood the prompt


def parent_key(doc: Document) -> tuple | None:
    """Section 11: the tenant is part of the key. Two tenants' "handbook.md — Leave"
    sections are different parents: joined together, one tenant's hit would carry the
    other tenant's text into the prompt."""
    meta = doc.metadata
    if meta.get("section"):
        return "section", meta.get("tenant"), meta.get("source"), meta["section"]
    if isinstance(meta.get("page"), int):
        return "page", meta.get("tenant"), meta.get("source"), meta["page"]
    return None  # no bigger unit to expand to


def join_chunks(chunks: list[Document]) -> str:
    """Join neighbouring chunks in order, dropping the text they share (the overlap)."""
    chunks = sorted(chunks, key=lambda c: c.metadata.get("start_index", 0))
    text, covered = "", 0
    for chunk in chunks:
        # Contextual chunks start with an added context line: the original text follows it.
        content = chunk.page_content.removeprefix(chunk.metadata.get("context", ""))
        start = chunk.metadata.get("start_index")
        if isinstance(start, int) and start < covered:  # overlaps what we already have
            text += content[covered - start:]
        else:
            text += ("\n" if text else "") + content
        if isinstance(start, int):
            covered = max(covered, start + len(content))
    return text


class ParentExpander:
    def __init__(self, corpus: Corpus):
        self.corpus = corpus

    def expand(self, hits: list[Document]) -> list[Document]:
        """Replace each hit by its parent. Two hits from one section give ONE parent."""
        groups: dict[tuple, list[Document]] = {}
        for doc in self.corpus.documents():
            if (key := parent_key(doc)) is not None:
                groups.setdefault(key, []).append(doc)
        result, seen = [], set()
        for hit in hits:
            key = parent_key(hit)
            if key is None or key not in groups:
                key = ("chunk", *doc_key(hit))  # nothing bigger: keep the chunk itself
                if key not in seen:
                    seen.add(key)
                    result.append(hit)
                continue
            if key in seen:
                continue
            seen.add(key)
            text = join_chunks(groups[key])[:MAX_PARENT_CHARS]
            result.append(Document(page_content=text, id=hit.id,
                                   metadata={**hit.metadata, "parent": True}))
        return result
