import pytest
from types import SimpleNamespace
from unittest.mock import patch

import llm.client as llm_client
from config.settings import Settings
from llm.client import LLMClient, LLMInitializationError


def test_llm_provider_loads_correctly():
    with patch.dict("os.environ", {"LLM_PROVIDER": "groq"}, clear=False):
        settings = Settings()
        assert settings.llm_provider == "groq"


def test_gemini_key_loads_correctly():
    with patch.dict("os.environ", {"GEMINI_API_KEY": "gemini-key"}, clear=False):
        settings = Settings()
        assert settings.gemini_api_key == "gemini-key"


def test_groq_key_loads_correctly():
    with patch.dict("os.environ", {"GROQ_API_KEY": "groq-key"}, clear=False):
        settings = Settings()
        assert settings.groq_api_key == "groq-key"


def test_provider_selection_works():
    fake_settings = SimpleNamespace(
        llm_provider="groq",
        gemini_api_key=None,
        groq_api_key="groq-key",
        groq_model="openai/gpt-oss-20b",
        llm_model="gemini-3.5-flash-lite",
        llm_temperature=0.7,
        llm_max_tokens=2048,
        llm_timeout=30,
    )

    with patch.object(llm_client, "settings", fake_settings), patch("llm.client.GroqProvider") as mock_groq:
        mock_groq.return_value.initialize.return_value = None
        mock_groq.return_value.client = object()
        mock_groq.return_value.initialized = True
        client = LLMClient()
        assert client.provider_name == "groq"
        mock_groq.assert_called_once()


def test_invalid_provider_raises_error():
    fake_settings = SimpleNamespace(llm_provider="openai", gemini_api_key=None, groq_api_key=None)

    with patch.object(llm_client, "settings", fake_settings):
        with pytest.raises(LLMInitializationError):
            LLMClient()


def test_portfolio_model_defaults():
    """Fresh installs use the same Groq model as our live smoke test."""
    with patch.dict("os.environ", {}, clear=True):
        settings = Settings(_env_file=None)
        assert settings.groq_model == "openai/gpt-oss-20b"
        assert settings.llm_model == "gemini-3.5-flash-lite"
