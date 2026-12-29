"""
Shared test setup. Section 13 organises the tests in three layers:

    layer          folder              runs                          needs
    unit           tests/*.py          always (pytest)               nothing: offline, free
    integration    tests/integration/  pytest --integration          Docker: qdrant, postgres, redis
    live           tests/live/         pytest --live                 OPENROUTER_API_KEY
                                                                 (costs cents)

The folder decides the layer (pytest_collection_modifyitems below), so a test can't
forget its marker. Without the flag a layer is SKIPPED, with a reason that says how
to run it. With the flag, a missing service FAILS: a test you asked for must not quietly
skip itself.

Unit tests may not use the network: `no_network` turns any connection outside this
machine into an error, so "offline" is checked, not just promised.
"""

import os
import socket
from pathlib import Path

import pytest

from app.config import Settings
from tests.fakes import NetworkBlocked

TESTS = Path(__file__).parent
LAYERS = {"integration": "needs Docker services: docker compose up -d qdrant postgres redis",
          "live": "calls OpenRouter (needs OPENROUTER_API_KEY, costs a few cents)"}


def pytest_addoption(parser):
    for layer, why in LAYERS.items():
        parser.addoption(f"--{layer}", action="store_true", help=f"also run tests that {why}")
    parser.addoption("--update-snapshots", action="store_true",
                     help="rewrite tests/snapshots/ from the current code (review the diff!)")


def pytest_collection_modifyitems(config, items):
    for item in items:
        for layer, why in LAYERS.items():
            if layer in Path(item.path).relative_to(TESTS).parts:
                item.add_marker(getattr(pytest.mark, layer))
            if item.get_closest_marker(layer) and not config.getoption(layer):
                item.add_marker(pytest.mark.skip(reason=f"run with --{layer}: it {why}"))


# ---------------------------------------------------------------
# No network in unit tests
# ---------------------------------------------------------------
LOCAL = {"127.0.0.1", "::1", "localhost"}  # this machine: asyncio uses it on Windows


@pytest.fixture(autouse=True)
def no_network(request, monkeypatch):
    if any(request.node.get_closest_marker(layer) for layer in LAYERS):
        return  # integration and live tests talk to real services on purpose
    connect, connect_ex = socket.socket.connect, socket.socket.connect_ex

    def check(address):
        host = address[0] if isinstance(address, tuple) else None  # None: a Unix socket
        if host is not None and host not in LOCAL:
            raise NetworkBlocked(f"a unit test tried to connect to {address}. Use a fake "
                                 "(tests/fakes.py), or move the test to tests/integration/")

    def guarded(sock, address):
        check(address)
        return connect(sock, address)

    def guarded_ex(sock, address):
        check(address)
        return connect_ex(sock, address)

    monkeypatch.setattr(socket.socket, "connect", guarded)
    monkeypatch.setattr(socket.socket, "connect_ex", guarded_ex)


@pytest.fixture(autouse=True)
def no_disk_caches(monkeypatch):
    """Section 15: tests never read or write storage/cache.db and storage/usage.db, and the
    answer cache is off unless a test turns it on: a test asking the same question twice
    expects two answers from its scripted LLM, not one and a cache hit.

    Section 16: nor storage/feedback.db, and no trace ever leaves a test (TRACING=off).
    Section 17: nor storage/index.db."""
    monkeypatch.setenv("CACHE", "off")
    monkeypatch.setenv("CACHE_DB", ":memory:")
    monkeypatch.setenv("USAGE_DB", ":memory:")
    monkeypatch.setenv("FEEDBACK_DB", ":memory:")
    monkeypatch.setenv("TRACING", "off")
    # Section 17: the document index in memory; ingestion in the test's own process
    monkeypatch.setenv("INDEX_DB", ":memory:")
    monkeypatch.setenv("INGEST_QUEUE", "inline")


# ---------------------------------------------------------------
# Settings and snapshots
# ---------------------------------------------------------------
@pytest.fixture
def settings() -> Settings:
    """Settings for tests: a dummy key, and never read your real .env file.

    Section 9's extras are off: no web search (tests never touch the network), no company
    database, no grading (the earlier sections' tests script every LLM reply, and grading
    adds one). tests/test_agentic.py switches them on where it needs them.
    Section 10: no image descriptions (one vision call per image); tests/test_multimodal.py
    passes a fake describer instead."""
    return Settings(_env_file=None, openrouter_api_key="sk-test-not-a-real-key",
                    web_search="off", sql_database="", grade_documents=False,
                    image_descriptions="off")


@pytest.fixture
def snapshot(request):
    """Compare text with tests/snapshots/<name>.txt: snapshot("rag_answer", text).

    The first time (or with --update-snapshots) the file is written and the test fails,
    so a new snapshot is always looked at before it is committed."""
    update = request.config.getoption("update_snapshots")

    def check(name: str, text: str) -> None:
        path = TESTS / "snapshots" / f"{name}.txt"
        if update or not path.exists():
            path.parent.mkdir(exist_ok=True)
            path.write_text(text, encoding="utf-8", newline="\n")
            if not update:
                pytest.fail(f"new snapshot {path.name} written: review it, then rerun")
            return
        expected = path.read_text(encoding="utf-8")
        assert text == expected, (f"{path.name} changed. If the change is intended: "
                                  "pytest --update-snapshots, then review `git diff`")

    return check


@pytest.fixture(scope="session")
def openrouter_key() -> str:
    """The real key, for live tests only (read from the environment or .env)."""
    configured = Settings().openrouter_api_key
    key = os.environ.get("OPENROUTER_API_KEY") or (
        configured.get_secret_value() if configured else ""
    )
    if not key or key.startswith("sk-test"):
        pytest.fail("live tests need OPENROUTER_API_KEY (in the environment or .env)")
    return key
