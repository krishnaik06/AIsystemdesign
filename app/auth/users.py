"""
Users, tenants and API keys (Section 11).

    tenant   a customer company. Its documents, conversations and users are its own:
             nothing ever crosses from one tenant to another.
    user     a person (or a script) in ONE tenant, with a role and some groups.
    role     admin: may upload and delete the tenant's documents · member: may ask
    group    who inside the tenant may read a document: "everyone", or a group like "hr"

An API key is a long random secret, shown ONCE when it is created. We store only its
SHA-256 hash: someone who steals the database can't use the keys in it. (Passwords need a
slow hash, bcrypt or scrypt, because people pick guessable ones. A key of 32 random bytes
can't be guessed, so a fast hash is enough.)

    store = UserStore.from_settings(settings)
    alice = store.add("northwind", "alice", role="admin", groups=["hr"])
    key = store.new_key(alice.id)          # "dm_3q2...": give it to alice, once
    store.user_for_key(key)                # → alice    (each request)
"""

import hashlib
import re
import secrets
import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Literal

from app.config import ROOT, Settings

Role = Literal["admin", "member"]
ROLES: tuple[Role, ...] = ("admin", "member")
EVERYONE = "everyone"  # the group every user of a tenant is in
KEY_PREFIX = "dm_"  # recognisable in logs and by secret scanners (like GitHub's "ghp_")
NAME = re.compile(r"^[a-z0-9][a-z0-9_-]{0,39}$")  # tenants, user names and groups


def check_name(value: str, what: str) -> str:
    """Lowercase letters, digits, - and _: safe in ids, metadata, folders and URLs."""
    if not NAME.match(value):
        raise ValueError(f"{what} {value!r}: use 1-40 lowercase letters, digits, - or _")
    return value


@dataclass(frozen=True)
class User:
    id: str  # "northwind:alice": unique across every tenant
    tenant: str
    name: str
    role: Role = "member"
    groups: tuple[str, ...] = ()  # besides "everyone", which every user is in

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    def can_read(self) -> list[str]:
        """The document groups this user may read: ["everyone", "hr"]."""
        return [EVERYONE, *(g for g in self.groups if g != EVERYONE)]


def hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


TABLES = [
    """CREATE TABLE IF NOT EXISTS documind_users (
        id TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        name TEXT NOT NULL,
        role TEXT NOT NULL,
        groups TEXT NOT NULL DEFAULT '')""",
    """CREATE TABLE IF NOT EXISTS documind_api_keys (
        key_hash TEXT PRIMARY KEY,
        user_id TEXT NOT NULL REFERENCES documind_users(id),
        created_at TEXT NOT NULL)""",
]


class UserStore:
    """Users and API keys in SQLite (USERS_DB). One small table each."""

    def __init__(self, connection: sqlite3.Connection):
        self.db = connection
        self._lock = threading.Lock()
        for sql in TABLES:
            self._run(sql)

    @classmethod
    def from_settings(cls, settings: Settings) -> "UserStore":
        path = ROOT / settings.users_db
        path.parent.mkdir(parents=True, exist_ok=True)
        return cls(sqlite3.connect(path, check_same_thread=False))

    @classmethod
    def in_memory(cls) -> "UserStore":
        return cls(sqlite3.connect(":memory:", check_same_thread=False))

    def _run(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            rows = self.db.execute(sql, params).fetchall()
            self.db.commit()
            return rows

    @staticmethod
    def _user(row: tuple) -> User:
        user_id, tenant, name, role, groups = row
        return User(user_id, tenant, name, role, tuple(g for g in groups.split(",") if g))

    def add(self, tenant: str, name: str, role: Role = "member",
            groups: list[str] | tuple[str, ...] = ()) -> User:
        """Create a user, or update the role and groups of one that exists."""
        check_name(tenant, "tenant")
        check_name(name, "user name")
        if role not in ROLES:
            raise ValueError(f"role {role!r}: use one of {', '.join(ROLES)}")
        groups = tuple(sorted({check_name(g, "group") for g in groups} - {EVERYONE}))
        user = User(f"{tenant}:{name}", tenant, name, role, groups)
        self._run("INSERT INTO documind_users VALUES (?, ?, ?, ?, ?) ON CONFLICT(id) DO "
                  "UPDATE SET role = excluded.role, groups = excluded.groups",
                  (user.id, tenant, name, role, ",".join(groups)))
        return user

    def get(self, user_id: str) -> User | None:
        rows = self._run("SELECT id, tenant, name, role, groups FROM documind_users "
                         "WHERE id = ?", (user_id,))
        return self._user(rows[0]) if rows else None

    def list(self, tenant: str | None = None) -> list[User]:
        if tenant is None:
            rows = self._run("SELECT id, tenant, name, role, groups FROM documind_users "
                             "ORDER BY id")
        else:
            rows = self._run("SELECT id, tenant, name, role, groups FROM documind_users "
                             "WHERE tenant = ? ORDER BY id", (tenant,))
        return [self._user(row) for row in rows]

    def new_key(self, user_id: str) -> str:
        """A new API key for the user. Returned ONCE: only its hash is stored."""
        if self.get(user_id) is None:
            raise ValueError(f"no user {user_id}")
        key = KEY_PREFIX + secrets.token_urlsafe(32)
        self._run("INSERT INTO documind_api_keys VALUES (?, ?, ?)",
                  (hash_key(key), user_id, datetime.now(UTC).isoformat(timespec="seconds")))
        return key

    def revoke_keys(self, user_id: str) -> int:
        """Delete every key of the user (a leaked key, someone who left). Returns how many."""
        count = self._run("SELECT COUNT(*) FROM documind_api_keys WHERE user_id = ?",
                          (user_id,))[0][0]
        self._run("DELETE FROM documind_api_keys WHERE user_id = ?", (user_id,))
        return count

    def remove(self, user_id: str) -> bool:
        self.revoke_keys(user_id)
        existed = self.get(user_id) is not None
        self._run("DELETE FROM documind_users WHERE id = ?", (user_id,))
        return existed

    def user_for_key(self, key: str) -> User | None:
        """Who sent this key, or None. Looked up by hash: the key itself isn't stored."""
        if not key.startswith(KEY_PREFIX):
            return None
        rows = self._run(
            "SELECT u.id, u.tenant, u.name, u.role, u.groups FROM documind_api_keys k "
            "JOIN documind_users u ON u.id = k.user_id WHERE k.key_hash = ?",
            (hash_key(key),))
        return self._user(rows[0]) if rows else None
