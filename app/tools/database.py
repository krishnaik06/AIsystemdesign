"""
The company database: SQL that an LLM writes, run safely.

Text-to-SQL means running code that a model wrote, built from what a user typed. So the
database never trusts the query. Four walls, each enough on its own for most mistakes:

    1. one statement     "SELECT 1; DROP TABLE employees" is refused before it runs
    2. read-only file    the connection is opened with mode=ro: SQLite itself refuses writes
    3. an authorizer     SQLite asks us about every action: we allow reading, nothing else
                         (no ATTACH of another file, no PRAGMA, no writes)
    4. limits            at most SQL_MAX_ROWS rows, and a query stops after ~2 seconds

In production, add a fifth: a database user that can only SELECT the tables the bot may
see. Never give the bot the credentials your application uses.
"""

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from app.config import ROOT, Settings

SEED = ROOT / "data" / "database" / "northwind.sql"
TIME_LIMIT = 2.0  # seconds a query may run

# What a SELECT needs. Everything else (INSERT, DELETE, ATTACH, PRAGMA...) is denied.
ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
           getattr(sqlite3, "SQLITE_RECURSIVE", 33)}  # WITH RECURSIVE


class UnsafeQuery(ValueError):
    """The query was refused before it ran."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple]
    truncated: bool  # True: there were more rows than max_rows

    def as_table(self) -> str:
        """A Markdown table: what the LLM reads, and what citations quote from."""
        if not self.rows:
            return "(no rows)"
        lines = ["| " + " | ".join(self.columns) + " |",
                 "|" + "---|" * len(self.columns)]
        lines += ["| " + " | ".join("" if v is None else str(v) for v in row) + " |"
                  for row in self.rows]
        if self.truncated:
            lines.append(f"(only the first {len(self.rows)} rows)")
        return "\n".join(lines)


def check_sql(sql: str) -> str:
    """Wall 1: exactly one statement, and it must read (SELECT or WITH ... SELECT)."""
    sql = sql.strip().rstrip(";").strip()
    if not sql:
        raise UnsafeQuery("The query is empty.")
    if ";" in sql:
        raise UnsafeQuery("Only one statement at a time.")
    if sql.split(None, 1)[0].lower() not in {"select", "with"}:
        raise UnsafeQuery("Only SELECT queries are allowed.")
    return sql


def only_reads(action, *_):
    """Wall 3: SQLite calls this for every action a statement takes."""
    return sqlite3.SQLITE_OK if action in ALLOWED else sqlite3.SQLITE_DENY


class SqlDatabase:
    """A SQLite file the bot may read. Each query gets its own short-lived connection."""

    def __init__(self, path: Path | str, max_rows: int = 50):
        self.path, self.max_rows = Path(path), max_rows

    @classmethod
    def from_settings(cls, settings: Settings) -> "SqlDatabase | None":
        """SQL_DATABASE empty → None: the graph has no database route."""
        if not settings.sql_database:
            return None
        path = Path(settings.sql_database)
        return cls(path if path.is_absolute() else ROOT / path, settings.sql_max_rows)

    def ensure(self, rebuild: bool = False) -> None:
        """Create the file from data/database/northwind.sql if it isn't there yet."""
        if self.path.exists() and not rebuild:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.unlink(missing_ok=True)
        with sqlite3.connect(self.path) as connection:  # the only writable connection
            connection.executescript(SEED.read_text(encoding="utf-8"))
        connection.close()

    def connect(self) -> sqlite3.Connection:
        self.ensure()
        # Wall 2: mode=ro, so even a query that slipped through could not write.
        connection = sqlite3.connect(f"file:{self.path.as_posix()}?mode=ro", uri=True,
                                     check_same_thread=False)
        connection.set_authorizer(only_reads)  # wall 3
        deadline = time.monotonic() + TIME_LIMIT  # wall 4: a non-zero return aborts it
        connection.set_progress_handler(lambda: int(time.monotonic() > deadline), 10_000)
        return connection

    def schema(self) -> str:
        """The CREATE TABLE statements, comments included: what the LLM writes SQL from."""
        connection = self.connect()
        try:
            rows = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' ORDER BY rowid").fetchall()
        finally:
            connection.close()
        return "\n\n".join(sql for (sql,) in rows)

    def run(self, sql: str) -> QueryResult:
        """Run one checked SELECT. Raises UnsafeQuery or sqlite3.Error."""
        sql = check_sql(sql)
        connection = self.connect()
        try:
            cursor = connection.execute(sql)
            rows = cursor.fetchmany(self.max_rows + 1)  # one extra: were there more?
            columns = [c[0] for c in cursor.description or []]
        finally:
            connection.close()
        return QueryResult(columns, rows[:self.max_rows], len(rows) > self.max_rows)

    def document(self, sql: str, result: QueryResult) -> Document:
        """The result as a passage, so generate can answer from it and cite it."""
        return Document(
            page_content=f"SQL query:\n{sql}\n\nResult:\n{result.as_table()}",
            metadata={"source": self.path.name, "section": "SQL query", "origin": "database",
                      "file_type": "sql"},
        )
