import pytest
from unittest.mock import MagicMock, patch

from llm.client import LLMClient, LLMInitializationError
from llm.providers.base import BaseLLMProvider
from llm.providers.gemini import GeminiProvider
from llm.providers.groq import GroqProvider
from config.settings import settings
from llm.schemas import LLMResponse, StructuredLLMResponse


class DummyStructuredResponse(StructuredLLMResponse):
    answer: str
    confidence: float = 0.7


class TestProviderBase:
    def test_base_provider_interface(self):
        class ConcreteProvider(BaseLLMProvider):
            def initialize(self):
                self.initialized = True

            def generate(self, prompt: str):
                return LLMResponse(content="ok", model="dummy", success=True)

            def generate_structured(self, prompt: str, response_schema, system_prompt=None):
                return response_schema(answer="ok", confidence=0.8)

        provider = ConcreteProvider()
        provider.initialize()
        assert provider.initialized is True
        assert provider.generate("hi").content == "ok"


class TestGeminiProvider:
    @patch("llm.providers.gemini.genai.configure")
    @patch("llm.providers.gemini.genai.GenerativeModel")
    def test_gemini_provider_initialization(self, mock_model, mock_configure):
        provider = GeminiProvider(api_key="test-key", model_name="gemini-1.5-flash")
        provider.initialize()

        mock_configure.assert_called_once_with(api_key="test-key")
        assert mock_model.called

    def test_gemini_provider_generate_uses_client(self):
        provider = GeminiProvider(api_key="test-key", model_name="gemini-1.5-flash")
        provider.client = MagicMock()
        provider.client.generate_content.return_value.text = "hello"

        response = provider.generate("Test prompt")

        assert response.success is True
        assert response.content == "hello"


class TestGroqProvider:
    @patch("llm.providers.groq.Groq")
    def test_groq_provider_initialization(self, mock_groq_cls):
        mock_client = MagicMock()
        mock_groq_cls.return_value = mock_client

        provider = GroqProvider(api_key="test-key", model_name="llama-3.1-70b-versatile")
        provider.initialize()

        mock_groq_cls.assert_called_once_with(api_key="test-key")
        assert provider.client is mock_client

    def test_groq_provider_generate_uses_client(self):
        provider = GroqProvider(api_key="test-key", model_name="llama-3.1-70b-versatile")
        provider.client = MagicMock()
        provider.client.chat.completions.create.return_value.choices[0].message.content = "groq reply"

        response = provider.generate("Test prompt")

        assert response.success is True
        assert response.content == "groq reply"


class TestLLMClientProviderSelection:
    def test_provider_creation_for_gemini(self):
        with patch.object(settings, "llm_provider", "gemini"), patch.object(settings, "gemini_api_key", "key"):
            client = LLMClient()
            assert client.provider_name == "gemini"

    @patch("llm.providers.groq.Groq")
    def test_provider_creation_for_groq(self, mock_groq):
        with patch.object(settings, "llm_provider", "groq"), patch.object(settings, "groq_api_key", "key"):
            client = LLMClient()
            assert client.provider_name == "groq"

    def test_invalid_provider_raises(self):
        with patch.object(settings, "llm_provider", "unknown"):
            with pytest.raises(LLMInitializationError):
                LLMClient()


class TestLLMClientGenerationWithProvider:
    def test_generate_returns_error_for_uninitialized_provider(self):
        with patch.object(settings, "llm_provider", "gemini"), patch.object(settings, "gemini_api_key", None):
            client = LLMClient()
            response = client.generate("hi")
            assert response.success is False
            assert response.error is not None
