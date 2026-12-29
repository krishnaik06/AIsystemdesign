"""Section 8: conversational memory. Offline: Redis is faked, Postgres is optional.

Every session store must pass the same contract tests. Section 13: the contract also runs
on a REAL Redis and a REAL Postgres (the integration layer), which checks that fakeredis
behaves like Redis on everything these tests use:

    docker compose up -d redis postgres
    uv run --all-extras pytest --integration tests/test_memory.py

The tests write only where your app doesn't: Redis database 15 and a Postgres schema
named documind_test. Point them elsewhere with TEST_REDIS_URL and TEST_POSTGRES_URL.
"""

import os
import sqlite3
from datetime import UTC, datetime, timedelta

import fakeredis
import pytest
from langchain_core.language_models import FakeListChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

import app.memory.store as memory_store
from app.config import Settings
from app.generation.generator import HISTORY_LIMIT, recent
from app.memory import ConversationMemory, SessionNotFound, get_session_store
from app.memory.context import context_window, count_tokens
from app.memory.store import (
    InMemorySessionStore,
    PostgresSessionStore,
    RedisSessionStore,
    Session,
    SqliteSessionStore,
    StoredMessage,
)

POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL",
                              "postgresql://documind:documind@localhost:5432/documind")
REDIS_URL = os.environ.get("TEST_REDIS_URL", "redis://localhost:6379/15")


def postgres_store():
    psycopg = pytest.importorskip("psycopg", reason="uv sync --extra postgres")
    connection = psycopg.connect(POSTGRES_URL, autocommit=True)
    connection.execute("CREATE SCHEMA IF NOT EXISTS documind_test")
    connection.execute("SET search_path TO documind_test")  # never the app's own tables
    for table in ("documind_messages", "documind_sessions"):
        connection.execute(f"DROP TABLE IF EXISTS {table}")  # start clean
    return PostgresSessionStore(connection)


def redis_server_store():
    import redis

    client = redis.Redis.from_url(REDIS_URL, decode_responses=True)
    client.flushdb()  # database 15 by default: not the app's database 0
    return RedisSessionStore(client, 3600)


STORES = {
    "memory": InMemorySessionStore,
    "sqlite": lambda: SqliteSessionStore(sqlite3.connect(":memory:", check_same_thread=False)),
    "redis": lambda: RedisSessionStore(fakeredis.FakeRedis(decode_responses=True), 3600),
    "redis-server": redis_server_store,  # integration: a real Redis
    "postgres": postgres_store,  # integration: a real Postgres
}
INTEGRATION = {"redis-server", "postgres"}


@pytest.fixture(params=[pytest.param(name, marks=pytest.mark.integration) if name in INTEGRATION
                        else name for name in STORES])
def store(request):
    return STORES[request.param]()


def turn(question: str, answer: str) -> list[StoredMessage]:
    return [StoredMessage("user", question), StoredMessage("assistant", answer)]


def test_now_advances_when_system_clock_repeats(monkeypatch):
    previous = datetime.now(UTC)
    monkeypatch.setattr(memory_store, "_last_now", previous)

    class RepeatedClock:
        @staticmethod
        def now(tz):
            return previous

    monkeypatch.setattr(memory_store, "datetime", RepeatedClock)
    assert memory_store.now() == (
        previous + timedelta(microseconds=1)
    ).isoformat(timespec="microseconds")


# ---------------------------------------------------------------
# The contract: every backend behaves the same
# ---------------------------------------------------------------
def test_a_new_session_is_empty_and_untitled(store):
    session = store.create()
    loaded = store.get(session.id)
    assert (loaded.id, loaded.title, loaded.messages) == (session.id, "", [])
    assert (loaded.summary, loaded.summarized) == ("", 0)
    assert len(session.id) >= 20  # unguessable


def test_messages_come_back_in_order_and_the_first_question_titles_it(store):
    session = store.create()
    store.append(session.id, turn("How many days of PTO do I get?", "24 days."))
    store.append(session.id, turn("And sick leave?", "10 days."))

    loaded = store.get(session.id)
    assert [(m.role, m.content) for m in loaded.messages] == [
        ("user", "How many days of PTO do I get?"), ("assistant", "24 days."),
        ("user", "And sick leave?"), ("assistant", "10 days.")]
    assert loaded.title == "How many days of PTO do I get?"
    assert loaded.updated_at >= loaded.created_at


def test_a_long_first_question_makes_a_short_title(store):
    session = store.create()
    store.append(session.id, turn("word " * 40, "ok"))
    assert len(store.get(session.id).title) == 60 and store.get(session.id).title.endswith("…")


def test_a_given_title_is_kept(store):
    session = store.create("Leave questions")
    store.append(session.id, turn("PTO?", "24 days."))
    assert store.get(session.id).title == "Leave questions"


def test_the_summary_is_stored_beside_the_messages(store):
    session = store.create()
    store.append(session.id, turn("PTO?", "24 days."))
    store.set_summary(session.id, "Asked about PTO: 24 days.", 2)
    loaded = store.get(session.id)
    assert (loaded.summary, loaded.summarized) == ("Asked about PTO: 24 days.", 2)
    assert len(loaded.messages) == 2  # the transcript is never rewritten


def test_list_shows_the_most_recently_used_first(store):
    first, second = store.create("first"), store.create("second")
    store.append(first.id, turn("again", "yes"))  # first is now the most recent
    listed = store.list()
    assert [s.id for s in listed] == [first.id, second.id]
    assert all(s.messages == [] for s in listed)  # the list doesn't load messages
    assert len(store.list(limit=1)) == 1


def test_delete_forgets_everything(store):
    session = store.create()
    store.append(session.id, turn("PTO?", "24 days."))
    assert store.delete(session.id) is True
    assert store.get(session.id) is None
    assert store.list() == []
    assert store.delete(session.id) is False  # already gone


def test_an_unknown_session_is_none(store):
    assert store.get("no-such-session") is None
    store.ping()  # reachable


def test_redis_sessions_expire_on_their_own():
    redis = fakeredis.FakeRedis(decode_responses=True)
    store = RedisSessionStore(redis, ttl_seconds=3600)
    session = store.create()
    store.append(session.id, turn("PTO?", "24 days."))
    assert 0 < redis.ttl(f"documind:session:{session.id}:messages") <= 3600

    redis.delete(f"documind:session:{session.id}")  # what an expired TTL does
    assert store.get(session.id) is None
    assert store.list() == []  # and the index is cleaned up


# ---------------------------------------------------------------
# The factory: SESSION_STORE picks the backend
# ---------------------------------------------------------------
def test_the_factory_picks_the_store(settings, tmp_path):
    memory = settings.model_copy(update={"session_store": "memory"})
    assert isinstance(get_session_store(memory), InMemorySessionStore)

    path = tmp_path / "sessions.db"
    sqlite = settings.model_copy(update={"session_store": "sqlite", "sqlite_path": str(path)})
    store = get_session_store(sqlite)
    store.append(store.create().id, turn("PTO?", "24 days."))
    again = get_session_store(sqlite)  # a restart: a new connection to the same file
    assert again.get(store.list()[0].id).messages[0].content == "PTO?"


def test_memory_settings_are_checked():
    with pytest.raises(ValidationError, match="KEEP_RECENT"):
        Settings(_env_file=None, summarize_after=4, keep_recent=4)
    with pytest.raises(ValidationError, match="POSTGRES_URL"):
        Settings(_env_file=None, session_store="postgres")


# ---------------------------------------------------------------
# Context engineering: what goes into the prompt
# ---------------------------------------------------------------
def session_with(n_turns: int, summary: str = "", summarized: int = 0) -> Session:
    messages = [m for i in range(n_turns) for m in turn(f"question {i}", f"answer {i}")]
    return Session("s", "t", "now", "now", summary, summarized, messages)


def test_the_window_is_the_conversation_when_it_fits():
    window = context_window(session_with(2), max_tokens=1000)
    assert [(m.type, m.content) for m in window] == [
        ("human", "question 0"), ("ai", "answer 0"), ("human", "question 1"), ("ai", "answer 1")]


def test_the_summary_comes_first_and_replaces_what_it_covers():
    window = context_window(session_with(3, "They asked about PTO.", summarized=4), 1000)
    assert isinstance(window[0], SystemMessage) and "They asked about PTO." in window[0].content
    assert [m.content for m in window[1:]] == ["question 2", "answer 2"]


def test_over_budget_the_oldest_messages_go_first():
    session = session_with(10, "Summary.", summarized=0)
    window = context_window(session, max_tokens=60)
    assert window[0].content.endswith("Summary.")  # the summary always stays
    assert window[-1].content == "answer 9"  # the newest stay
    assert window[1].type == "human"  # never starts with an orphaned answer
    assert count_tokens(window) <= 60
    assert len(window) < 21


def test_recent_keeps_the_summary_however_long_the_history():
    history = [SystemMessage("Summary.")] + [HumanMessage(str(i)) for i in range(30)]
    kept = recent(history)
    assert kept[0].content == "Summary." and len(kept) == HISTORY_LIMIT + 1
    assert recent([AIMessage(str(i)) for i in range(30)])[0].content == "20"  # as before


# ---------------------------------------------------------------
# ConversationMemory: remember, then summarize when it gets long
# ---------------------------------------------------------------
def memory_with(replies: list[str], **knobs) -> ConversationMemory:
    knobs = {"summarize_after": 4, "keep_recent": 2, **knobs}
    return ConversationMemory(InMemorySessionStore(), FakeListChatModel(responses=replies),
                              **knobs)


def test_unknown_session_raises():
    with pytest.raises(SessionNotFound):
        memory_with([]).load("nope")


def test_compact_waits_until_the_conversation_is_long():
    memory = memory_with(["A summary."])
    session = memory.start()
    for i in range(2):
        memory.remember(session.id, f"q{i}", f"a{i}")
    assert memory.compact(session.id) is False  # 4 messages: not more than summarize_after


def test_compact_summarizes_all_but_the_latest_messages():
    memory = memory_with(["They asked q0-q1; answers a0-a1."])
    session = memory.start()
    for i in range(3):
        memory.remember(session.id, f"q{i}", f"a{i}")

    assert memory.compact(session.id) is True
    session = memory.load(session.id)
    assert session.summary == "They asked q0-q1; answers a0-a1."
    assert session.summarized == 4  # 6 messages - keep_recent 2
    history = memory.history(session)
    assert [m.content for m in history[1:]] == ["q2", "a2"]
    assert memory.compact(session.id) is False  # nothing new to fold in


def test_the_next_summary_builds_on_the_last_one():
    llm = FakeListChatModel(responses=["First summary.", "Second summary."])
    memory = ConversationMemory(InMemorySessionStore(), llm, summarize_after=4, keep_recent=2)
    session = memory.start()
    for i in range(3):
        memory.remember(session.id, f"q{i}", f"a{i}")
    memory.compact(session.id)
    for i in range(3, 5):
        memory.remember(session.id, f"q{i}", f"a{i}")
    assert memory.compact(session.id) is True
    assert memory.load(session.id).summarized == 8
    assert memory.load(session.id).summary == "Second summary."


def test_without_an_llm_it_only_trims():
    memory = ConversationMemory(InMemorySessionStore(), None, summarize_after=4, keep_recent=2)
    session = memory.start()
    for i in range(5):
        memory.remember(session.id, f"q{i}", f"a{i}")
    assert memory.compact(session.id) is False


# ---------------------------------------------------------------
# The CLI reads the same store
# ---------------------------------------------------------------
def test_cli_lists_and_shows_saved_conversations(settings, tmp_path, monkeypatch, capsys):
    from app import cli

    sqlite = settings.model_copy(update={"sqlite_path": str(tmp_path / "s.db")})
    monkeypatch.setattr(cli, "get_settings", lambda: sqlite)
    memory = ConversationMemory.from_settings(sqlite, llm=None)
    session = memory.start()
    memory.remember(session.id, "How much PTO?", "24 days.")

    cli.cmd_sessions(None)
    listing = capsys.readouterr().out
    assert "1 conversation(s) in sqlite" in listing and session.id in listing
    cli.cmd_sessions(session.id)
    shown = capsys.readouterr().out
    assert "How much PTO?" in shown and "2 messages stored" in shown
    with pytest.raises(SystemExit, match="No saved conversation"):
        cli.cmd_sessions("nope")
