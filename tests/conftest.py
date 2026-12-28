"""
Shared test setup. Every test runs OFFLINE: no API key, no network, no cost.
"""

import pytest

from app.config import Settings


@pytest.fixture
def settings() -> Settings:
    """Settings for tests: a dummy key, and never read your real .env file."""
    return Settings(_env_file=None, openrouter_api_key="sk-test-not-a-real-key")
