import pytest
from pydantic import ValidationError

from app.config import Settings
from app.providers.embeddings import get_embeddings
from app.providers.llm import get_llm


def test_defaults(settings):
    assert settings.app_name == "DocuMind"
    assert settings.llm_model == "nvidia/nemotron-3.5-super-vl:free"
    assert settings.embedding_model == "openai/text-embedding-3-small"
    assert settings.temperature == 0.0


def test_environment_variables_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_MODEL", "openai/gpt-4o")
    monkeypatch.setenv("TEMPERATURE", "0.5")
    monkeypatch.setenv("OPENROUTER_API_KEY", "router-test-key")
    monkeypatch.setenv("OPENROUTER_BASE_URL", "https://router.example/v1")
    settings = Settings(_env_file=None)
    assert settings.llm_model == "openai/gpt-4o"
    assert settings.temperature == 0.5
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "router-test-key"
    assert settings.openrouter_base_url == "https://router.example/v1"


def test_bad_values_fail_early(monkeypatch):
    monkeypatch.setenv("TEMPERATURE", "very hot")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_api_key_is_hidden_when_printed(settings):
    assert "sk-test" not in str(settings)
    assert settings.openrouter_api_key is not None
    assert "sk-test" not in repr(settings.openrouter_api_key)


def test_get_llm_uses_settings(settings):
    llm = get_llm(settings)  # builds the client only; no API call is made
    assert llm.model_name == settings.llm_model
    assert llm.temperature == settings.temperature


def test_providers_require_openrouter_key(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    settings = Settings(_env_file=None)

    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_llm(settings)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        get_embeddings(settings)
