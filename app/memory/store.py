"""
Where conversations are kept: one SessionStore interface, four backends.

    SESSION_STORE   kept in                     survives a restart   shared by servers
    memory          the server's RAM            no                   no
    sqlite          a file (storage/sessions.db) yes                 no (one machine)
    redis           a Redis server              yes (until the TTL)  yes
    postgres        a Postgres server           yes                  yes

The rest of the app only uses SessionStore's methods, so switching backends is a
setting, not a code change: the same pattern as the vector stores in Section 3.

A session is one conversation: its messages, in order, plus a running summary of the
oldest ones (`summarized` = how many leading messages the summary already covers).
Messages are never rewritten: the summary sits beside them. So the full transcript is
always there to show, and only what goes into the PROMPT shrinks (memory/context.py).

Section 11: a session has an OWNER, the user who started it ("northwind:alice"). The API
lists only your own sessions, and answers 404 for anyone else's, as if it didn't exist.
"""

import json
import secrets
import sqlite3
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Literal

from app.config import ROOT, Settings

Role = Literal["user", "assistant"]
TITLE_LENGTH = 60  # a session is titled with the start of its first question
_now_lock = threading.Lock()
_last_now: datetime | None = None


def now() -> str:
    """Monotonic ISO text, UTC: sorts correctly as plain text in every backend."""
    global _last_now
    with _now_lock:
        stamp = datetime.now(UTC)
        if _last_now is not None and stamp <= _last_now:
            stamp = _last_now + timedelta(microseconds=1)
        _last_now = stamp
        return stamp.isoformat(timespec="microseconds")


def _timestamp_score(stamp: str) -> int:
    """Exact Unix microseconds, safely representable as a Redis sorted-set score."""
    delta = datetime.fromisoformat(stamp).astimezone(UTC) - datetime(1970, 1, 1, tzinfo=UTC)
    return delta.days * 86_400_000_000 + delta.seconds * 1_000_000 + delta.microseconds


def new_id() -> str:
    """Random and unguessable: whoever knows the id can read the conversation."""
    return secrets.token_urlsafe(16)


@dataclass
class StoredMessage:
    role: Role
    content: str
    created_at: str = field(default_factory=now)


@dataclass
class Session:
    id: str
    title: str
    created_at: str
    updated_at: str
    summary: str = ""  # the oldest messages, summarized (Section 8: long conversations)
    summarized: int = 0  # how many leading messages the summary covers
    messages: list[StoredMessage] = field(default_factory=list)  # empty in list()
    owner: str = ""  # Section 11: the user id who started it ("" = AUTH=off)


class SessionStore(ABC):
    """What every backend can do. Each method is one small read or write."""

    @abstractmethod
    def create(self, title: str = "", owner: str = "") -> Session: ...

    @abstractmethod
    def get(self, session_id: str) -> Session | None:
        """The session with all its messages, or None if there is no such session."""

    @abstractmethod
    def append(self, session_id: str, messages: list[StoredMessage]) -> None:
        """Add messages at the end, and give an untitled session its title."""

    @abstractmethod
    def set_summary(self, session_id: str, summary: str, summarized: int) -> None: ...

    @abstractmethod
    def list(self, limit: int = 20, owner: str | None = None) -> list[Session]:
        """The most recently used sessions first, WITHOUT their messages.

        owner: only that user's sessions (Section 11). None: everyone's (the CLI)."""

    @abstractmethod
    def delete(self, session_id: str) -> bool:
        """True if it existed."""

    def ping(self) -> None:
        """Raise if the store can't be reached (GET /health/ready)."""
        self.list(limit=1)


def title_from(messages: list[StoredMessage]) -> str:
    first = next((m.content for m in messages if m.role == "user"), "")
    first = " ".join(first.split())  # one line
    return first if len(first) <= TITLE_LENGTH else first[:TITLE_LENGTH - 1] + "…"


# ---------------------------------------------------------------
# memory: a dict in this process
# ---------------------------------------------------------------
class InMemorySessionStore(SessionStore):
    def __init__(self):
        self._sessions: dict[str, Session] = {}
        self._lock = threading.Lock()  # requests run in several threads

    def create(self, title: str = "", owner: str = "") -> Session:
        stamp = now()
        session = Session(new_id(), title, stamp, stamp, owner=owner)
        with self._lock:
            self._sessions[session.id] = session
        return replace(session, messages=[])

    def get(self, session_id: str) -> Session | None:
        with self._lock:
            session = self._sessions.get(session_id)
            # A copy: the caller can't change what is stored by accident
            return replace(session, messages=list(session.messages)) if session else None

    def append(self, session_id: str, messages: list[StoredMessage]) -> None:
        with self._lock:
            session = self._sessions[session_id]
            session.messages.extend(messages)
            session.title = session.title or title_from(messages)
            session.updated_at = now()

    def set_summary(self, session_id: str, summary: str, summarized: int) -> None:
        with self._lock:
            session = self._sessions[session_id]
            session.summary, session.summarized = summary, summarized

    def list(self, limit: int = 20, owner: str | None = None) -> list[Session]:
        with self._lock:
            mine = [s for s in self._sessions.values() if owner is None or s.owner == owner]
            newest = sorted(mine, key=lambda s: s.updated_at, reverse=True)
            return [replace(s, messages=[]) for s in newest[:limit]]

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None


# ---------------------------------------------------------------
# sqlite and postgres: two tables, the same SQL
# ---------------------------------------------------------------
TABLES = [
    """CREATE TABLE IF NOT EXISTS documind_sessions (
        id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        summary TEXT NOT NULL DEFAULT '',
        summarized INTEGER NOT NULL DEFAULT 0,
        owner TEXT NOT NULL DEFAULT '')""",
    """CREATE TABLE IF NOT EXISTS documind_messages (
        session_id TEXT NOT NULL,
        position INTEGER NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        created_at TEXT NOT NULL,
        PRIMARY KEY (session_id, position))""",
]
SESSION_COLUMNS = "id, title, created_at, updated_at, summary, summarized, owner"


class SqlSessionStore(SessionStore):
    """Works with any DB-API connection: sqlite3 and psycopg both have .execute().

    The SQL is written with ? placeholders; Postgres's driver wants %s, so subclasses
    set PLACEHOLDER. One connection behind a lock is enough for one API server.
    (A busy Postgres deployment would use a connection pool instead.)
    """

    PLACEHOLDER = "?"

    def __init__(self, connection):
        self.db = connection
        self._lock = threading.Lock()
        for sql in TABLES:
            self._run(sql)
        self._add_owner_column()

    def _add_owner_column(self) -> None:
        """A database made before Section 11 has no owner column: add it (a migration).
        Its old sessions get owner '': nobody's, so no signed-in user can see them."""
        try:
            self._run("SELECT owner FROM documind_sessions LIMIT 0")
        except Exception:
            self.db.rollback()
            self._run("ALTER TABLE documind_sessions ADD COLUMN owner TEXT NOT NULL DEFAULT ''")

    def _run(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            cursor = self.db.execute(sql.replace("?", self.PLACEHOLDER), params)
            rows = cursor.fetchall() if cursor.description else []  # only SELECTs have rows
            self.db.commit()
            return rows

    @staticmethod
    def _session(row: tuple, messages: list[StoredMessage] | None = None) -> Session:
        *columns, owner = row  # SESSION_COLUMNS, owner last
        return Session(*columns, messages=messages or [], owner=owner)

    def create(self, title: str = "", owner: str = "") -> Session:
        stamp = now()
        session = Session(new_id(), title, stamp, stamp, owner=owner)
        self._run("INSERT INTO documind_sessions (id, title, created_at, updated_at, owner) "
                  "VALUES (?, ?, ?, ?, ?)", (session.id, title, stamp, stamp, owner))
        return session

    def get(self, session_id: str) -> Session | None:
        rows = self._run(f"SELECT {SESSION_COLUMNS} FROM documind_sessions WHERE id = ?",
                         (session_id,))
        if not rows:
            return None
        messages = self._run("SELECT role, content, created_at FROM documind_messages "
                             "WHERE session_id = ? ORDER BY position", (session_id,))
        return self._session(rows[0], [StoredMessage(*row) for row in messages])

    def append(self, session_id: str, messages: list[StoredMessage]) -> None:
        start = self._run("SELECT COUNT(*) FROM documind_messages WHERE session_id = ?",
                          (session_id,))[0][0]
        for position, m in enumerate(messages, start=start):
            self._run("INSERT INTO documind_messages VALUES (?, ?, ?, ?, ?)",
                      (session_id, position, m.role, m.content, m.created_at))
        # CASE: keep the title if there is one, else title it from the first question
        self._run("UPDATE documind_sessions SET updated_at = ?, "
                  "title = CASE WHEN title = '' THEN ? ELSE title END WHERE id = ?",
                  (now(), title_from(messages), session_id))

    def set_summary(self, session_id: str, summary: str, summarized: int) -> None:
        self._run("UPDATE documind_sessions SET summary = ?, summarized = ? WHERE id = ?",
                  (summary, summarized, session_id))

    def list(self, limit: int = 20, owner: str | None = None) -> list[Session]:
        if owner is None:
            rows = self._run(f"SELECT {SESSION_COLUMNS} FROM documind_sessions "
                             "ORDER BY updated_at DESC LIMIT ?", (limit,))
        else:
            rows = self._run(f"SELECT {SESSION_COLUMNS} FROM documind_sessions WHERE owner = ? "
                             "ORDER BY updated_at DESC LIMIT ?", (owner, limit))
        return [self._session(row) for row in rows]

    def delete(self, session_id: str) -> bool:
        self._run("DELETE FROM documind_messages WHERE session_id = ?", (session_id,))
        existed = self._run("SELECT 1 FROM documind_sessions WHERE id = ?", (session_id,))
        self._run("DELETE FROM documind_sessions WHERE id = ?", (session_id,))
        return bool(existed)


class SqliteSessionStore(SqlSessionStore):
    PLACEHOLDER = "?"


class PostgresSessionStore(SqlSessionStore):
    PLACEHOLDER = "%s"


# ---------------------------------------------------------------
# redis: a hash per session, a list of messages, an index sorted by time
# ---------------------------------------------------------------
class RedisSessionStore(SessionStore):
    """
        documind:session:<id>            hash: title, created_at, updated_at, summary...
        documind:session:<id>:messages   list: one JSON message per item, in order
        documind:sessions                sorted set: id → last used (to list the newest)
        documind:sessions:<owner>        the same, for one user's sessions (Section 11)

    Every write renews the TTL: a conversation nobody touches for SESSION_TTL_DAYS
    disappears on its own. Redis does the cleanup; no cron job needed.
    """

    PREFIX = "documind:session:"
    INDEX = "documind:sessions"

    def __init__(self, client, ttl_seconds: int):
        self.redis, self.ttl = client, ttl_seconds  # client: redis.Redis(decode_responses=True)

    def _keys(self, session_id: str) -> tuple[str, str]:
        return f"{self.PREFIX}{session_id}", f"{self.PREFIX}{session_id}:messages"

    def _index(self, owner: str | None) -> str:
        return self.INDEX if owner is None else f"{self.INDEX}:{owner}"

    def _touch(self, pipe, session_id: str, stamp: str, owner: str) -> None:
        info, messages = self._keys(session_id)
        score = _timestamp_score(stamp)
        pipe.hset(info, "updated_at", stamp)
        pipe.zadd(self.INDEX, {session_id: score})
        pipe.zadd(self._index(owner), {session_id: score})
        pipe.expire(info, self.ttl)
        pipe.expire(messages, self.ttl)

    def create(self, title: str = "", owner: str = "") -> Session:
        stamp = now()
        session = Session(new_id(), title, stamp, stamp, owner=owner)
        pipe = self.redis.pipeline()  # several commands, one round trip
        pipe.hset(self._keys(session.id)[0], mapping={
            "title": title, "created_at": stamp, "summary": "", "summarized": 0,
            "owner": owner})
        self._touch(pipe, session.id, stamp, owner)
        pipe.execute()
        return session

    def _session(self, session_id: str, data: dict) -> Session:
        return Session(session_id, data["title"], data["created_at"], data["updated_at"],
                       data.get("summary", ""), int(data.get("summarized", 0)),
                       owner=data.get("owner", ""))

    def get(self, session_id: str) -> Session | None:
        info, messages = self._keys(session_id)
        data = self.redis.hgetall(info)
        if not data:
            return None  # never existed, or expired
        session = self._session(session_id, data)
        session.messages = [StoredMessage(**json.loads(m))
                            for m in self.redis.lrange(messages, 0, -1)]
        return session

    def append(self, session_id: str, messages: list[StoredMessage]) -> None:
        info, key = self._keys(session_id)
        pipe = self.redis.pipeline()
        pipe.rpush(key, *[json.dumps(m.__dict__, ensure_ascii=False) for m in messages])
        self._touch(pipe, session_id, now(), self.redis.hget(info, "owner") or "")
        pipe.execute()
        if not self.redis.hget(info, "title"):
            self.redis.hset(info, "title", title_from(messages))

    def set_summary(self, session_id: str, summary: str, summarized: int) -> None:
        self.redis.hset(self._keys(session_id)[0],
                        mapping={"summary": summary, "summarized": summarized})

    def list(self, limit: int = 20, owner: str | None = None) -> list[Session]:
        sessions, index = [], self._index(owner)
        for session_id in self.redis.zrevrange(index, 0, limit - 1):
            data = self.redis.hgetall(self._keys(session_id)[0])
            if data:
                sessions.append(self._session(session_id, data))
            else:  # expired: drop it from the index too
                self.redis.zrem(index, session_id)
        return sessions

    def delete(self, session_id: str) -> bool:
        owner = self.redis.hget(self._keys(session_id)[0], "owner") or ""
        removed = self.redis.delete(*self._keys(session_id))
        self.redis.zrem(self.INDEX, session_id)
        self.redis.zrem(self._index(owner), session_id)
        return removed > 0


# ---------------------------------------------------------------
# The factory: the only place that knows which backend is used
# ---------------------------------------------------------------
def get_session_store(settings: Settings) -> SessionStore:
    """SESSION_STORE in .env → the store. Redis and Postgres need their extra installed."""
    if settings.session_store == "memory":
        return InMemorySessionStore()
    if settings.session_store == "sqlite":
        path = ROOT / settings.sqlite_path
        path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: API requests use it from several threads (the lock
        # in SqlSessionStore makes that safe)
        return SqliteSessionStore(sqlite3.connect(path, check_same_thread=False))
    if settings.session_store == "redis":
        try:
            import redis
        except ImportError as error:
            raise RuntimeError("SESSION_STORE=redis needs the redis package: "
                               "uv sync --extra redis") from error
        client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        return RedisSessionStore(client, ttl_seconds=settings.session_ttl_days * 86_400)
    if settings.session_store == "postgres":
        try:
            import psycopg
        except ImportError as error:
            raise RuntimeError("SESSION_STORE=postgres needs psycopg: "
                               "uv sync --extra postgres") from error
        url = settings.postgres_url.get_secret_value()
        return PostgresSessionStore(psycopg.connect(url, autocommit=True))
    raise ValueError(f"Unknown SESSION_STORE {settings.session_store!r}")
