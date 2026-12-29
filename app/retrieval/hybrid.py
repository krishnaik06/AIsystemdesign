"""
Hybrid search: vector search + BM25 keyword search, merged with Reciprocal Rank Fusion.

Why both?
    Vectors match MEANING:  "time off" finds "paid leave", even with no shared words.
    BM25 matches WORDS:     "MFA", "Torstraße 88", "P2" are found exactly, where an
                            embedding may blur them with similar-looking text.
Each one catches what the other misses, so we run both and merge the two rankings.

    question ─┬─► vector search ─► [c7, c2, c9, ...] ─┐
              └─► BM25 search   ─► [c2, c4, c7, ...] ─┴─► RRF ─► [c2, c7, c4, c9, ...]
"""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from typing import Any, Literal

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import VectorStore
from pydantic import ConfigDict, PrivateAttr

from app.retrieval.corpus import Corpus
from app.retrieval.filters import Filters, python_filter, to_native_filter

# ---------------------------------------------------------------
# 1. BM25: the classic keyword ranking (used by search engines for decades)
# ---------------------------------------------------------------
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how",
    "i", "in", "is", "it", "my", "of", "on", "or", "the", "to", "what", "when", "where",
    "which", "who", "why", "with", "you", "your",
}


def tokenize(text: str) -> list[str]:
    """Lowercase words and numbers, minus very common words: "What's MFA?" → ["s", "mfa"]."""
    return [t for t in re.findall(r"\w+", text.lower()) if t not in STOPWORDS]


class BM25:
    """Score = how often the query's words appear in a chunk, weighted by how RARE they are.

    k1 limits the reward for repeating a word; b corrects for long chunks (which contain
    more words by chance). 1.5 and 0.75 are the usual values.
    """

    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents, self.k1, self.b = documents, k1, b
        # Index the section title too: "Leave Policy > Sick Leave" is useful keywords.
        self.term_counts = [
            Counter(tokenize(f"{d.metadata.get('section', '')} {d.page_content}"))
            for d in documents
        ]
        self.lengths = [sum(tc.values()) for tc in self.term_counts]
        self.avg_length = sum(self.lengths) / len(documents) if documents else 0.0
        self.doc_freq = Counter(term for tc in self.term_counts for term in tc)

    def idf(self, term: str) -> float:
        """Rare words matter more: "MFA" (in 1 chunk) beats "policy" (in 20)."""
        n, df = len(self.documents), self.doc_freq.get(term, 0)
        return math.log(1 + (n - df + 0.5) / (df + 0.5))

    def score(self, query_terms: list[str], i: int) -> float:
        tc, norm = self.term_counts[i], 1 - self.b + self.b * self.lengths[i] / self.avg_length
        return sum(
            self.idf(t) * tc[t] * (self.k1 + 1) / (tc[t] + self.k1 * norm)
            for t in query_terms if t in tc
        )

    def search(self, query: str, k: int,
               keep: Callable[[Document], bool] | None = None) -> list[Document]:
        """The k best chunks for `query` (only those passing `keep`, if given)."""
        terms = tokenize(query)
        scored = [
            (self.score(terms, i), doc) for i, doc in enumerate(self.documents)
            if keep is None or keep(doc)
        ]
        scored = [(s, doc) for s, doc in scored if s > 0]  # no shared word = not a match
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [doc for _, doc in scored[:k]]


# ---------------------------------------------------------------
# 2. Reciprocal Rank Fusion: merge several rankings into one
# ---------------------------------------------------------------
def doc_key(doc: Document) -> tuple:
    """The same chunk can come back from different searches: recognise it by its content."""
    return doc.metadata.get("source"), doc.page_content


def reciprocal_rank_fusion(rankings: list[list[Document]], k: int = 60) -> list[Document]:
    """score(chunk) = Σ 1 / (k + rank) over every ranking it appears in.

    Only RANKS are used, never raw scores, so rankings on different scales (cosine
    similarity vs BM25) can be merged fairly. k = 60 is the value from the original paper:
    it keeps one first place from outweighing several good placings.
    """
    scores: dict[tuple, float] = defaultdict(float)
    first_seen: dict[tuple, Document] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            key = doc_key(doc)
            first_seen.setdefault(key, doc)
            scores[key] += 1 / (k + rank)
    best = sorted(scores, key=scores.__getitem__, reverse=True)
    return [
        Document(page_content=first_seen[key].page_content, id=first_seen[key].id,
                 metadata={**first_seen[key].metadata, "fusion_score": round(scores[key], 4)})
        for key in best
    ]


# ---------------------------------------------------------------
# 3. The retriever the graph uses
# ---------------------------------------------------------------
class HybridRetriever(BaseRetriever):
    """Vector search, or vector + BM25 merged with RRF. Returns up to `k` chunks.

    Use it like any LangChain retriever:  retriever.invoke("question", filters={...})
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_store: VectorStore
    k: int = 20
    mode: Literal["vector", "hybrid"] = "hybrid"
    # Section 11, fail closed: refuse any search whose filters lack these keys
    # (AUTH=on: ("tenant", "group")). Forgetting the scope raises, it never searches all.
    required: tuple[str, ...] = ()
    _corpus: Corpus = PrivateAttr()
    _bm25: BM25 | None = PrivateAttr(default=None)
    _bm25_version: int = PrivateAttr(default=-1)

    def model_post_init(self, context: Any) -> None:
        self._corpus = Corpus(self.vector_store)

    def bm25(self) -> BM25:
        """The keyword index, rebuilt only when the stored chunks changed."""
        documents = self._corpus.documents()
        if self._bm25 is None or self._bm25_version != self._corpus.version:
            self._bm25, self._bm25_version = BM25(documents), self._corpus.version
        return self._bm25

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun,
        filters: Filters | None = None,
    ) -> list[Document]:
        missing = [key for key in self.required if key not in (filters or {})]
        if missing:
            raise PermissionError(f"search refused: no {' or '.join(missing)} filter")
        native = to_native_filter(self.vector_store, filters)
        search_kwargs = {"filter": native} if native is not None else {}
        by_meaning = self.vector_store.similarity_search(query, k=self.k, **search_kwargs)
        if self.mode == "vector":
            return by_meaning
        keep = python_filter(filters) if filters else None
        by_keywords = self.bm25().search(query, self.k, keep)
        return reciprocal_rank_fusion([by_meaning, by_keywords])[: self.k]
