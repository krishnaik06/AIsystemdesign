"""Drive the Streamlit UI headlessly. No API calls are made."""

import pytest
from streamlit.testing.v1 import AppTest

from app.config import ROOT, get_settings

APP = str(ROOT / "ui" / "streamlit_app.py")


@pytest.fixture(autouse=True)
def fresh_settings():
    get_settings.cache_clear()  # each test sees its own environment variables
    yield
    get_settings.cache_clear()


def test_missing_key_shows_setup_instructions(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "")  # environment beats .env
    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert "OPENAI_API_KEY is not set" in app.error[0].value


def test_empty_store_invites_loading_samples(monkeypatch, tmp_path):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    app = AppTest.from_file(APP, default_timeout=60).run()

    assert not app.exception
    assert app.sidebar.metric[0].value == "0"
    assert "Load sample documents" in app.info[0].value
