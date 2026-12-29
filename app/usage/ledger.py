"""
Section 15: cost per user. Every answered request is one row: who, when, how long, how
many tokens, how much. Then "what did Alice spend today?" is one SQL query.

    USAGE_DB=storage/usage.sqlite      the ledger (":memory:" in tests)
    USER_DAILY_BUDGET_USD=0.50         a user who spent this much today gets 429 until
                                       tomorrow (UTC). 0 = no limit

The budget is also a defence: OWASP's LLM10, "unbounded consumption". Section 14 noted
DocuMind had no per-user limit: one script asking questions in a loop could run up the
bill. Now it can, at most, spend one user's daily budget.

SQLite is enough for one server. Several API servers share Postgres, or send the rows to
the observability stack (Section 16), which keeps them anyway.
"""

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from app.usage.tracker import Usage

SCHEMA = """
CREATE TABLE IF NOT EXISTS usage (
    at          TEXT NOT NULL,         -- UTC, ISO 8601
    user_id     TEXT NOT NULL,         -- "" when AUTH=off
    tenant      TEXT NOT NULL,
    route       TEXT NOT NULL,
    cache       TEXT NOT NULL,         -- "", "exact" or "semantic"
    latency_ms  REAL NOT NULL,
    input_tokens  INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cost_usd    REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS usage_user_at ON usage (user_id, at);
"""


@dataclass
class Totals:
    requests: int = 0
    cached: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    avg_latency_ms: float = 0.0


def today() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


class UsageLedger:
    def __init__(self, path: str | Path = ":memory:"):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript(SCHEMA)
        self._lock = threading.Lock()  # one connection, many request threads

    @classmethod
    def from_settings(cls, settings) -> "UsageLedger":
        return cls(settings.usage_db)

    def record(self, usage: Usage, *, user_id: str = "", tenant: str = "", route: str = "",
               cache: str = "") -> None:
        with self._lock, self.db:
            self.db.execute(
                "INSERT INTO usage VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (datetime.now(UTC).isoformat(timespec="seconds"), user_id, tenant, route,
                 cache, usage.latency_ms, usage.input_tokens, usage.output_tokens,
                 usage.cost_usd))

    def totals(self, user_id: str | None = None, since: str = "") -> Totals:
        """One user's totals (None: everyone), from `since` (a date or time, UTC) on."""
        where, args = "at >= ?", [since]
        if user_id is not None:
            where, args = where + " AND user_id = ?", [*args, user_id]
        with self._lock:
            row = self.db.execute(
                "SELECT COUNT(*), SUM(cache != ''), SUM(input_tokens), SUM(output_tokens), "
                f"SUM(cost_usd), AVG(latency_ms) FROM usage WHERE {where}", args).fetchone()
        return Totals(row[0], row[1] or 0, row[2] or 0, row[3] or 0, row[4] or 0.0, row[5] or 0.0)

    def by_user(self, since: str = "", tenant: str | None = None) -> dict[str, Totals]:
        """Admins: every user's totals (of one tenant), biggest spender first."""
        where, args = "at >= ?", [since]
        if tenant is not None:
            where, args = where + " AND tenant = ?", [*args, tenant]
        with self._lock:
            rows = self.db.execute(
                "SELECT user_id, COUNT(*), SUM(cache != ''), SUM(input_tokens), "
                f"SUM(output_tokens), SUM(cost_usd), AVG(latency_ms) FROM usage WHERE {where} "
                "GROUP BY user_id ORDER BY SUM(cost_usd) DESC", args).fetchall()
        return {r[0]: Totals(r[1], r[2] or 0, r[3] or 0, r[4] or 0, r[5] or 0.0, r[6] or 0.0)
                for r in rows}

    def spent_today(self, user_id: str) -> float:
        return self.totals(user_id, since=today()).cost_usd

    def over_budget(self, user_id: str, budget_usd: float) -> bool:
        """True when this user has spent their daily budget (budget 0: never)."""
        return budget_usd > 0 and self.spent_today(user_id) >= budget_usd
