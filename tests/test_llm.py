"""
Tests for LLM module.

Tests the LLM client, schemas, and prompt management.
Uses mocking to avoid calling real APIs.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from llm.client import LLMClient, LLMAPIError, LLMInitializationError
from llm.schemas import (
    LLMRequest,
    LLMResponse,
    AnalysisResponse,
    DecisionResponse,
)
from llm.prompts import get_prompt, list_available_prompts
from config.settings import settings


class TestLLMConfiguration:
    """Test LLM configuration loading."""
    
    def test_config_loads_llm_settings(self) -> None:
        """Test that LLM settings load from configuration."""
        assert settings.llm_model is not None
        assert settings.llm_temperature >= 0.0
        assert settings.llm_temperature <= 1.0
        assert settings.llm_max_tokens > 0
        assert settings.llm_timeout > 0
    
    def test_config_has_gemini_fields(self) -> None:
        """Test that Gemini-specific configuration exists."""
        # These should exist even if not set
        assert hasattr(settings, "gemini_api_key")
        assert hasattr(settings, "llm_model")
        assert hasattr(settings, "llm_temperature")
        assert hasattr(settings, "llm_max_tokens")
    
    def test_config_default_values(self) -> None:
        """Test default configuration values."""
        assert settings.llm_model == "gemini-3.5-flash-lite"
        assert settings.llm_temperature == 0.7
        assert settings.llm_max_tokens == 2048
        assert settings.llm_max_retries == 3


class TestPromptManagement:
    """Test prompt template management."""
    
    def test_prompts_exist(self) -> None:
        """Test that all base prompts exist."""
        prompts = list_available_prompts()
        assert len(prompts) > 0
        assert "general_assistant" in prompts
        assert "reasoning" in prompts
        assert "supervisor" in prompts
    
    def test_get_prompt_returns_string(self) -> None:
        """Test that get_prompt returns string."""
        prompt = get_prompt("general_assistant")
        assert isinstance(prompt, str)
        assert len(prompt) > 0
    
    def test_get_prompt_invalid_name(self) -> None:
        """Test that get_prompt raises for invalid name."""
        with pytest.raises(KeyError):
            get_prompt("nonexistent_prompt")
    
    def test_prompt_content(self) -> None:
        """Test that prompts contain expected content."""
        reasoning_prompt = get_prompt("reasoning")
        
        # Should contain key sections
        assert "ROLE:" in reasoning_prompt
        assert "GOALS:" in reasoning_prompt
        assert "RESPONSIBILITIES:" in reasoning_prompt
    
    def test_all_prompts_accessible(self) -> None:
        """Test that all listed prompts are accessible."""
        prompts = list_available_prompts()
        
        for prompt_name in prompts:
            prompt = get_prompt(prompt_name)
            assert isinstance(prompt, str)
            assert len(prompt) > 0


class TestLLMSchemas:
    """Test LLM response schemas."""
    
    def test_llm_request_schema(self) -> None:
        """Test LLMRequest schema validation."""
        request = LLMRequest(prompt="Test prompt")
        assert request.prompt == "Test prompt"
        assert request.model is None
    
    def test_llm_response_schema(self) -> None:
        """Test LLMResponse schema validation."""
        response = LLMResponse(
            content="Test response",
            model="test-model",
            success=True,
        )
        assert response.content == "Test response"
        assert response.model == "test-model"
        assert response.success is True
    
    def test_llm_response_with_error(self) -> None:
        """Test LLMResponse with error."""
        response = LLMResponse(
            content="",
            model="test-model",
            success=False,
            error="API error",
        )
        assert response.success is False
        assert response.error == "API error"
    
    def test_analysis_response_schema(self) -> None:
        """Test AnalysisResponse schema."""
        response = AnalysisResponse(
            summary="Test summary",
            key_points=["Point 1", "Point 2"],
            confidence=0.8,
        )
        assert response.summary == "Test summary"
        assert len(response.key_points) == 2
        assert response.confidence == 0.8
    
    def test_decision_response_schema(self) -> None:
        """Test DecisionResponse schema."""
        response = DecisionResponse(
            decision="Recommended action",
            justification="Because of X",
            confidence=0.9,
        )
        assert response.decision == "Recommended action"
        assert response.justification == "Because of X"
        assert response.confidence == 0.9


class TestLLMClientInitialization:
    """Test LLM client initialization."""
    
    @patch("llm.client.genai.configure")
    @patch("llm.client.genai.GenerativeModel")
    def test_client_initialization_without_api_key(
        self, mock_model, mock_configure
    ) -> None:
        """Test client initialization without API key."""
        with patch.object(settings, "gemini_api_key", None):
            client = LLMClient()
            # Should not call configure without API key
            mock_configure.assert_not_called()
    
    @patch("llm.client.genai.configure")
    @patch("llm.client.genai.GenerativeModel")
    def test_client_initialization_with_api_key(
        self, mock_model, mock_configure
    ) -> None:
        """Test client initialization with API key."""
        with patch.object(settings, "gemini_api_key", "test-key"):
            client = LLMClient()
            mock_configure.assert_called_once_with(api_key="test-key")
            mock_model.assert_called_once()
    
    def test_client_is_initialized_check(self) -> None:
        """Test is_initialized method."""
        client = LLMClient()
        # Method should exist and return boolean
        result = client.is_initialized()
        assert isinstance(result, bool)


class TestLLMClientGeneration:
    """Test LLM client generation methods."""
    
    @patch("llm.client.genai.GenerativeModel")
    def test_generate_without_initialization(self, mock_model) -> None:
        """Test generate when client not initialized."""
        with patch.object(settings, "gemini_api_key", None):
            client = LLMClient()
            response = client.generate("Test prompt")
            
            assert response.success is False
            assert response.error is not None
    
    @patch("llm.client.genai.GenerativeModel")
    def test_generate_calls_make_request(self, mock_model) -> None:
        """Test that generate method exists and is callable."""
        client = LLMClient()
        # Should have generate method
        assert hasattr(client, "generate")
        assert callable(client.generate)
    
    def test_generate_with_system_prompt(self) -> None:
        """Test generate_with_system_prompt method exists."""
        client = LLMClient()
        assert hasattr(client, "generate_with_system_prompt")
        assert callable(client.generate_with_system_prompt)
    
    def test_generate_using_template(self) -> None:
        """Test generate_using_template method exists."""
        client = LLMClient()
        assert hasattr(client, "generate_using_template")
        assert callable(client.generate_using_template)
    
    def test_generate_structured_method_exists(self) -> None:
        """Test generate_structured method exists."""
        client = LLMClient()
        assert hasattr(client, "generate_structured")
        assert callable(client.generate_structured)


class TestLLMClientMethods:
    """Test LLM client public methods."""
    
    def test_get_model_info_without_initialization(self) -> None:
        """Test get_model_info when not initialized."""
        with patch.object(settings, "gemini_api_key", None):
            client = LLMClient()
            info = client.get_model_info()
            
            assert isinstance(info, dict)
            assert "status" in info or "model" in info
    
    def test_get_model_info_keys(self) -> None:
        """Test get_model_info returns expected keys."""
        client = LLMClient()
        info = client.get_model_info()
        
        assert isinstance(info, dict)
        # Should have model info
        assert len(info) > 0


class TestLLMErrorHandling:
    """Test LLM error handling."""
    
    def test_llm_api_error_exception(self) -> None:
        """Test LLMAPIError exception."""
        with pytest.raises(LLMAPIError):
            raise LLMAPIError("Test error")
    
    def test_llm_initialization_error_exception(self) -> None:
        """Test LLMInitializationError exception."""
        with pytest.raises(LLMInitializationError):
            raise LLMInitializationError("Init failed")
    
    def test_error_responses_handled(self) -> None:
        """Test that errors result in error responses."""
        client = LLMClient()
        
        # Should return response with error, not raise
        with patch.object(settings, "gemini_api_key", None):
            response = client.generate("Test")
            # Without initialization, should return error response
            assert isinstance(response, LLMResponse)


class TestLLMIntegration:
    """Integration tests for LLM module."""
    
    def test_client_creation_no_errors(self) -> None:
        """Test that client can be created without errors."""
        # Should not raise
        client = LLMClient()
        assert client is not None
    
    def test_get_llm_client_singleton(self) -> None:
        """Test get_llm_client returns singleton."""
        from llm import get_llm_client
        
        client1 = get_llm_client()
        client2 = get_llm_client()
        
        assert client1 is client2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
