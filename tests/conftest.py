"""
Shared test setup. Every test runs OFFLINE: no API key, no network, no cost.
"""

import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Settings for tests: a dummy key, and never read your real .env file.

    Section 9's extras are off: no web search (tests never touch the network), no company
    database, no grading (the earlier sections' tests script every LLM reply, and grading
    adds one). tests/test_agentic.py switches them on where it needs them.
    Section 10: no image descriptions (one vision call per image); tests/test_multimodal.py
    passes a fake describer instead."""
    return Settings(_env_file=None, openai_api_key="sk-test-not-a-real-key",
                    web_search="off", sql_database="", grade_documents=False,
                    image_descriptions="off")
