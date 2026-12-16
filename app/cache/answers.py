"""
Section 15: the answer cache. The fastest, cheapest model call is the one you don't make.

Employees ask the same things all the time ("how many days of leave?"). The first answer
costs ~2 s and a few model calls; the same question again comes back in ~5 ms, for free.

    CACHE=off        no cache
    CACHE=exact      the SAME question again: "How many leave days?" = "how many leave days ?"
                     (case, spaces and punctuation don't count). Free: a hash lookup
    CACHE=semantic   exact, then a question that MEANS the same: "How many days of annual
                     leave do I get?" ≈ "What's my yearly holiday allowance?" One embedding
                     call per question (~$0.000001): cosine ≥ SEMANTIC_CACHE_THRESHOLD

Semantic caching has one big danger: two questions can be close in meaning and still
need different answers. "Travel allowance in Berlin?" and "Travel allowance in Paris?"
embed almost the same (cosine ~0.95), and a wrong cached answer is worse than a slow
right one. So a semantic hit also needs the same KEY TERMS: numbers and names (words
with a capital letter inside the sentence). Berlin ≠ Paris → no hit. Tune the threshold
on your own question pairs: evals/cache_eval.py.

What is cached, and what never is:

    ✔ a first question (no conversation before it): "and for contractors?" means
      something different in every conversation
    ✔ answered from the documents, answerable, no guard warnings
    ✘ blocked questions, "I don't know", the database and the web: live data changes
    ✘ another user's scope: the key includes the filters, the tenant and the groups,
      so Acme never gets Northwind's cached answer (Section 11)

An answer is kept CACHE_TTL_HOURS, and the whole cache is cleared when documents are
ingested or deleted: a new handbook can change any answer.

One SQLite file (CACHE_DB) is enough for one server. Several servers share Redis
(exact) or a vector database (semantic): the idea is the same.
"""

import hashlib
import json
import math
import re
import sqlite3
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    key        TEXT PRIMARY KEY,     -- hash of namespace + scope + normalized question
    scope      TEXT NOT NULL,        -- hash of namespace + scope: semantic search within it
    question   TEXT NOT NULL,        -- as first asked (shown on a hit)
    terms      TEXT NOT NULL,        -- the key terms, JSON
    vector     TEXT,                 -- the question's embedding, JSON (semantic only)
    answer     TEXT NOT NULL,        -- what the graph returned, JSON
    created    REAL NOT NULL,
    expires    REAL NOT NULL,
    hits       INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS answers_scope ON answers (scope, expires);
"""

# What a cached answer holds: enough to rebuild the response, sources included.
KEPT = ("answer", "answerable", "citations", "queries", "route")
MAX_SCAN = 2000  # semantic: compare with at most this many recent answers of the scope


def normalize(question: str) -> str:
    """'  How many LEAVE days?! ' → 'how many leave days'"""
    text = unicodedata.normalize("NFKC", question).casefold()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def key_terms(question: str) -> set[str]:
    """The words that must match for a semantic hit: numbers and names.

    'What is the travel allowance in Berlin for 2025?' → {'berlin', '2025'}
    A capitalized FIRST word is just the start of a sentence; "I" is not a name.
    """
    words = re.findall(r"[\w'-]+", unicodedata.normalize("NFKC", question))
    terms = set()
    for i, word in enumerate(words):
        word = word.strip("'-")
        if any(c.isdigit() for c in word):
            terms.add(word.casefold())
        elif i > 0 and word[:1].isupper() and word != "I":
            terms.add(word.removesuffix("'s").casefold())
    return terms


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=False))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class Hit:
    kind: str  # "exact" or "semantic"
    state: dict  # the cached part of the graph's state
    question: str  # the question it was cached for
    similarity: float = 1.0


def to_json(state: dict) -> str:
    data = {key: state[key] for key in KEPT if key in state}
    data["documents"] = [{"text": d.page_content, "metadata": d.metadata}
                         for d in state.get("documents") or []]
    return json.dumps(data, default=str)


def from_json(text: str) -> dict:
    data = json.loads(text)
    data["documents"] = [Document(page_content=d["text"], metadata=d["metadata"])
                         for d in data.get("documents", [])]
    return data


def cacheable(state: dict) -> bool:
    """Only answers that are safe to give again, to anyone with the same scope."""
    from_documents = all((d.metadata.get("origin") or "documents") == "documents"
                         for d in state.get("documents") or [])
    return (not state.get("history")
            and state.get("route") in ("documents", "agent") and from_documents
            and state.get("answerable", False)
            and not state.get("warnings")
            and not (state.get("guard") or {}).get("blocked")
            and bool(state.get("answer")))


class AnswerCache:
    def __init__(self, path: str | Path = ":memory:", *, mode: str = "exact",
                 embeddings: Embeddings | None = None, threshold: float = 0.92,
                 ttl_hours: float = 24.0):
        if mode == "semantic" and embeddings is None:
            raise ValueError("CACHE=semantic needs an embedding model")
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.mode, self.embeddings = mode, embeddings
        self.threshold, self.ttl = threshold, ttl_hours * 3600
        self._lock = threading.Lock()
        self._vectors: dict[str, list[float]] = {}  # recent embeddings: lookup → store

    @classmethod
    def from_settings(cls, settings, embeddings: Embeddings | None = None) -> "AnswerCache":
        return cls(settings.cache_db, mode=settings.cache, embeddings=embeddings,
                   threshold=settings.semantic_cache_threshold,
                   ttl_hours=settings.cache_ttl_hours)

    # ---- keys ----
    @staticmethod
    def scope(state: dict, namespace: str) -> str:
        """Who may share an answer: the same graph settings (namespace), the same filters
        (Section 11 puts the tenant and the groups in them) and the same allowed routes."""
        return digest(namespace, state.get("filters") or {}, sorted(state.get("routes") or []))

    def key(self, state: dict, namespace: str) -> str:
        return digest(self.scope(state, namespace), normalize(state["question"]))

    def embed(self, question: str) -> list[float]:
        """One embedding call per question: lookup() embeds it, store() reuses it."""
        if question not in self._vectors:
            if len(self._vectors) >= 256:
                self._vectors.pop(next(iter(self._vectors)))  # the oldest
            self._vectors[question] = self.embeddings.embed_query(question)
        return self._vectors[question]

    # ---- read ----
    def lookup(self, state: dict, namespace: str = "") -> Hit | None:
        if state.get("history"):
            return None  # a follow-up depends on its conversation: never shared
        now = time.time()
        with self._lock:
            row = self.db.execute(
                "SELECT question, answer FROM answers WHERE key = ? AND expires > ?",
                (self.key(state, namespace), now)).fetchone()
        if row:
            self._count(self.key(state, namespace))
            return Hit("exact", from_json(row[1]), row[0])
        if self.mode != "semantic":
            return None
        vector = self.embed(state["question"])
        terms = key_terms(state["question"])
        with self._lock:
            rows = self.db.execute(
                "SELECT key, question, terms, vector, answer FROM answers "
                "WHERE scope = ? AND expires > ? AND vector IS NOT NULL "
                "ORDER BY created DESC LIMIT ?",
                (self.scope(state, namespace), now, MAX_SCAN)).fetchall()
        best, score = None, 0.0
        for row in rows:
            if set(json.loads(row[2])) != terms:
                continue  # Berlin ≠ Paris: never a hit, however close the meaning
            similarity = cosine(vector, json.loads(row[3]))
            if similarity > score:
                best, score = row, similarity
        if best is None or score < self.threshold:
            return None
        self._count(best[0])
        return Hit("semantic", from_json(best[4]), best[1], score)

    def nearest(self, question: str, others: list[str]) -> list[tuple[str, float, bool]]:
        """For tuning: each other question's similarity, and whether its key terms match."""
        vectors = self.embeddings.embed_documents([question, *others])
        terms = key_terms(question)
        return [(q, cosine(vectors[0], v), key_terms(q) == terms)
                for q, v in zip(others, vectors[1:], strict=True)]

    # ---- write ----
    def store(self, state: dict, namespace: str = "") -> bool:
        """Keep this answer, if it may be given again. True if it was stored."""
        if not cacheable(state):
            return False
        vector = None
        if self.mode == "semantic":
            vector = self.embed(state["question"])
        now = time.time()
        with self._lock, self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0)",
                (self.key(state, namespace), self.scope(state, namespace), state["question"],
                 json.dumps(sorted(key_terms(state["question"]))),
                 json.dumps(vector) if vector else None, to_json(state), now, now + self.ttl))
        return True

    def _count(self, key: str) -> None:
        with self._lock, self.db:
            self.db.execute("UPDATE answers SET hits = hits + 1 WHERE key = ?", (key,))

    def clear(self) -> int:
        """Forget every answer (new or deleted documents). Returns how many there were."""
        with self._lock, self.db:
            return self.db.execute("DELETE FROM answers").rowcount

    def stats(self) -> dict:
        with self._lock:
            n, hits = self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(hits), 0) FROM answers WHERE expires > ?",
                (time.time(),)).fetchone()
        return {"answers": n, "hits": hits, "mode": self.mode}
