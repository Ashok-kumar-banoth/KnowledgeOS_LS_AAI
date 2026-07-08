"""
Configuration tests for KnowledgeOS.

Tests the settings loading and application configuration.
"""

import os
import pytest
from config.settings import Settings


def test_settings_load_with_defaults() -> None:
    """Test that settings load with default values."""
    # Create a test settings instance
    test_settings = Settings()
    
    assert test_settings.app_name == "KnowledgeOS"
    assert test_settings.app_version == "0.2.0"
    assert test_settings.debug is False
    assert test_settings.log_level == "INFO"


def test_settings_load_from_env() -> None:
    """Test that settings can be loaded from environment variables."""
    os.environ["LLM_PROVIDER"] = "groq"
    os.environ["GROQ_API_KEY"] = "test_groq_key"
    os.environ["DEBUG"] = "True"

    try:
        test_settings = Settings()

        assert test_settings.llm_provider == "groq"
        assert test_settings.groq_api_key == "test_groq_key"
        assert test_settings.debug is True
    finally:
        os.environ.pop("LLM_PROVIDER", None)
        os.environ.pop("GROQ_API_KEY", None)
        os.environ.pop("DEBUG", None)


def test_settings_validate_required_configs() -> None:
    """Test that configuration validation works."""
    test_settings = Settings()
    
    # Should not raise any exception for valid configuration
    test_settings.validate_required_configs()


def test_settings_app_info() -> None:
    """Test that app information is correctly configured."""
    test_settings = Settings()
    
    assert test_settings.app_name == "KnowledgeOS"
    assert test_settings.app_version.startswith("0.2")
    assert len(test_settings.app_name) > 0
    assert len(test_settings.app_version) > 0


def test_settings_optional_configs() -> None:
    """Test that optional configurations can be None."""
    test_settings = Settings()

    assert test_settings.gemini_api_key is None or isinstance(test_settings.gemini_api_key, str)
    assert test_settings.groq_api_key is None or isinstance(test_settings.groq_api_key, str)
    assert test_settings.database_url is None or isinstance(test_settings.database_url, str)
    assert test_settings.vector_db_path is None or isinstance(test_settings.vector_db_path, str)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
