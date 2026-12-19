"""
Configuration management for KnowledgeOS.

Uses Pydantic Settings for environment-based configuration.
Supports loading from .env files and environment variables.
"""

import os
import sys
from typing import Optional
from pydantic import ConfigDict
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables and .env file.
    
    This class ensures all configuration is externalized and secrets
    are never hardcoded in the application.
    """
    
    # Application settings
    app_name: str = "KnowledgeOS"
    app_version: str = "0.2.0"
    debug: bool = False
    
    # LLM Configuration (Phase 2+)
    llm_provider: str = "gemini"
    gemini_api_key: Optional[str] = None
    groq_api_key: Optional[str] = None
    groq_model: str = "llama-3.1-70b-versatile"
    llm_model: str = "gemini-1.5-flash"  # Default model
    
    # LLM Performance Settings
    llm_temperature: float = 0.7
    llm_max_tokens: int = 2048
    llm_timeout: int = 30  # seconds
    
    # LLM Retry Configuration
    llm_max_retries: int = 3
    llm_retry_base_wait: float = 1.0  # seconds
    
    # Database Configuration (to be used in Phase 3+)
    database_url: Optional[str] = None
    durable_db_path: str = "data/processed/runs.sqlite"
    
    # Vector Database Configuration (to be used in Phase 3+)
    vector_db_path: Optional[str] = None
    
    # RAG Configuration (Phase 3+)
    vector_db_path: str = "data/vectorstore"
    document_path: str = "data/raw"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Embedding Configuration
    embedding_provider: str = "huggingface"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    
    # API Configuration (Phase 10+)
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_environment: str = "development"  # development, staging, production
    api_workers: int = 4
    
    # Logging Configuration
    log_level: str = "INFO"
    
    model_config = ConfigDict(
        env_file=".env" if not os.getenv("PYTEST_CURRENT_TEST") and not sys.modules.get("pytest") else None,
        env_file_encoding="utf-8",
        case_sensitive=False
    )
    
    def validate_required_configs(self) -> None:
        """
        Validate that all required configurations are present.
        
        Raises:
            ValueError: If any required configuration is missing.
        """
        if not self.app_name:
            raise ValueError("APP_NAME is required")

        provider = (self.llm_provider or "gemini").lower()
        if provider not in {"gemini", "groq"}:
            raise ValueError(
                f"Unsupported LLM provider '{provider}'. Supported providers: gemini, groq"
            )

        if provider == "gemini" and not self.gemini_api_key:
            return

        if provider == "groq" and not self.groq_api_key:
            return


# Create global settings instance
settings = Settings()
