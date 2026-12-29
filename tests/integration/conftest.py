"""Section 13: integration tests talk to REAL services, started with Docker:

    docker compose up -d qdrant postgres redis
    uv run --all-extras pytest --integration tests/integration tests/test_memory.py

Each test gets its own Qdrant collection, deleted afterwards, so the tests never touch
your app's data and can run against a shared server. TEST_QDRANT_URL picks another server.
"""

import os
import uuid

import httpx
import pytest
from qdrant_client import QdrantClient

from app.config import Settings
from app.providers.vectorstore import get_vector_store
from tests.fakes import KeywordEmbeddings

QDRANT_URL = os.environ.get("TEST_QDRANT_URL", "http://localhost:6333")


@pytest.fixture(scope="session")
def qdrant_url() -> str:
    """The server, checked once. Down → FAIL (you asked for --integration), with the fix."""
    try:
        httpx.get(f"{QDRANT_URL}/readyz", timeout=3).raise_for_status()
    except httpx.HTTPError as error:
        pytest.fail(f"no Qdrant server at {QDRANT_URL} ({error}). "
                    "Start one: docker compose up -d qdrant")
    return QDRANT_URL


@pytest.fixture
def qdrant_settings(qdrant_url) -> Settings:
    return Settings(_env_file=None, openrouter_api_key="sk-test-not-a-real-key",
                    vector_store="qdrant", qdrant_url=qdrant_url,
                    collection_name=f"test_{uuid.uuid4().hex[:12]}",  # one per test
                    image_descriptions="off", web_search="off", sql_database="",
                    grade_documents=False, reranker="none")


@pytest.fixture
def qdrant_store(qdrant_settings):
    store = get_vector_store(qdrant_settings, KeywordEmbeddings())
    yield store
    QdrantClient(url=qdrant_settings.qdrant_url).delete_collection(
        qdrant_settings.collection_name)
