"""
Section 16: 👍 / 👎. The users grade the answers, and the bad ones become test cases.

    POST /feedback   {"request_id": "a1b2c3d4e5f6", "score": "down", "comment": "wrong year"}

Every answer has a request_id (in ChatResponse and the X-Request-ID header). We keep the
question and the answer under it for FEEDBACK_KEEP_DAYS, so feedback that arrives later
still knows what it was about. Answers nobody graded are then deleted; graded ones stay:
they are what Section 13's evals were missing, real questions from real users.

    uv run python -m evals.feedback      👎 answers → candidate golden questions

With TRACING=langsmith the score is also attached to the answer's trace in LangSmith
(the run_id we chose for it), so "show me every 👎 trace" is one filter there.
"""

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS answers (
    request_id  TEXT PRIMARY KEY,
    run_id      TEXT NOT NULL,        -- the trace's root run (LangSmith)
    at          TEXT NOT NULL,        -- UTC, ISO 8601
    user_id     TEXT NOT NULL,        -- "" when AUTH=off
    tenant      TEXT NOT NULL,
    question    TEXT NOT NULL,
    answer      TEXT NOT NULL,
    route       TEXT NOT NULL,
    model       TEXT NOT NULL,
    sources     TEXT NOT NULL         -- the cited files, comma-separated
);
CREATE TABLE IF NOT EXISTS feedback (
    request_id  TEXT PRIMARY KEY REFERENCES answers (request_id),
    at          TEXT NOT NULL,
    score       INTEGER NOT NULL,     -- 1 = 👍, 0 = 👎
    comment     TEXT NOT NULL
);
"""


@dataclass
class Answer:
    request_id: str
    run_id: str
    at: str
    user_id: str
    tenant: str
    question: str
    answer: str
    route: str
    model: str
    sources: str
    score: int | None = None  # None: no feedback yet
    comment: str = ""


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


class FeedbackStore:
    def __init__(self, path: str | Path = ":memory:", keep_days: int = 30):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.keep_days = keep_days
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings) -> "FeedbackStore":
        return cls(settings.feedback_db, settings.feedback_keep_days)

    def remember(self, *, request_id: str, run_id: str, user_id: str, tenant: str,
                 question: str, answer: str, route: str, model: str, sources: str) -> None:
        with self._lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO answers VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (request_id, run_id, now(), user_id, tenant, question, answer,
                             route, model, sources))

    def answer(self, request_id: str) -> Answer | None:
        rows = self._select("WHERE a.request_id = ?", [request_id])
        return rows[0] if rows else None

    def add(self, request_id: str, score: int, comment: str = "") -> None:
        """Record (or change: a user may change their mind) the feedback on one answer."""
        with self._lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO feedback VALUES (?, ?, ?, ?)",
                            (request_id, now(), score, comment))

    def graded(self, score: int | None = None, since: str = "") -> list[Answer]:
        """Answers that got feedback (only 👎: score=0), oldest first."""
        where, args = "WHERE f.score IS NOT NULL AND a.at >= ?", [since]
        if score is not None:
            where, args = where + " AND f.score = ?", [*args, score]
        return self._select(where, args)

    def counts(self) -> dict[str, int]:
        with self._lock:
            answers, up, down = self.db.execute(
                "SELECT (SELECT COUNT(*) FROM answers), "
                "(SELECT COUNT(*) FROM feedback WHERE score = 1), "
                "(SELECT COUNT(*) FROM feedback WHERE score = 0)").fetchone()
        return {"answers": answers, "up": up, "down": down}

    def prune(self) -> int:
        """Delete answers older than keep_days that nobody graded. Returns how many."""
        cutoff = (datetime.now(UTC) - timedelta(days=self.keep_days)).isoformat(
            timespec="seconds")
        with self._lock, self.db:
            return self.db.execute(
                "DELETE FROM answers WHERE at < ? AND request_id NOT IN "
                "(SELECT request_id FROM feedback)", (cutoff,)).rowcount

    def _select(self, where: str, args: list) -> list[Answer]:
        with self._lock:
            rows = self.db.execute(
                "SELECT a.*, f.score, COALESCE(f.comment, '') FROM answers a "
                f"LEFT JOIN feedback f USING (request_id) {where} ORDER BY a.at", args).fetchall()
        return [Answer(*row) for row in rows]
