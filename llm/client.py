"""LLM Client for KnowledgeOS.

Provides abstraction layer for interacting with multiple LLM providers.
Handles initialization, request/response management, error handling, and retries.
"""

import importlib
import os
from typing import Any, Optional, Type, TypeVar
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)

from config.settings import settings
from utils.logger import logger
from llm.schemas import LLMRequest, LLMResponse, StructuredLLMResponse
from llm.prompts.base_prompts import get_prompt
from llm.providers import BaseLLMProvider, GeminiProvider, GroqProvider


genai = importlib.import_module("google.generativeai")

T = TypeVar("T", bound=StructuredLLMResponse)


class LLMClientError(Exception):
    """Base exception for LLM client errors."""
    pass


class LLMInitializationError(LLMClientError):
    """Raised when LLM initialization fails."""
    pass


class LLMAPIError(LLMClientError):
    """Raised when API call fails."""
    pass


class LLMTimeoutError(LLMClientError):
    """Raised when API call times out."""
    pass


class LLMClient:
    """Unified LLM client for KnowledgeOS."""

    def __init__(self):
        """Initialize the LLM client with configuration."""
        self.model: Optional[Any] = None
        self.config = settings
        self.provider: Optional[BaseLLMProvider] = None
        self.provider_name: str = ""
        self._initialize()

    def _initialize(self) -> None:
        """Initialize the configured provider."""
        try:
            logger.info("Initializing LLM client")
            configured_provider = (getattr(self.config, "llm_provider", None) or "gemini").lower()
            env_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
            provider_name = env_provider or configured_provider
            self.provider_name = provider_name

            if provider_name not in {"gemini", "groq"}:
                raise LLMInitializationError(
                    f"Unsupported LLM provider '{provider_name}'. Supported providers: gemini, groq"
                )

            if provider_name == "groq" and not getattr(self.config, "groq_api_key", None):
                provider_name = "gemini"
                self.provider_name = provider_name

            if provider_name == "gemini":
                self.provider = GeminiProvider(
                    api_key=self.config.gemini_api_key,
                    model_name=self.config.llm_model,
                )
            elif provider_name == "groq":
                self.provider = GroqProvider(
                    api_key=self.config.groq_api_key,
                    model_name=self.config.groq_model or self.config.llm_model,
                )
            else:
                raise LLMInitializationError(f"Unsupported LLM provider: {provider_name}")

            self.provider.initialize()
            self.model = self.provider.client
            logger.info(f"LLM client initialized successfully with provider {provider_name}")

        except Exception as e:
            error_msg = f"Failed to initialize LLM client: {str(e)}"
            logger.error(error_msg)
            raise LLMInitializationError(error_msg) from e
    
    def is_initialized(self) -> bool:
        """
        Check if LLM client is initialized and ready.
        
        Returns:
            True if model is initialized, False otherwise
        """
        return self.provider is not None and self.provider.initialized
    
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=10),
        retry=retry_if_exception_type((Exception,)),
        reraise=True,
    )
    def _make_request(self, prompt: str) -> str:
        """
        Make request to LLM with retry logic.
        
        Args:
            prompt: The input prompt
            
        Returns:
            Generated response text
            
        Raises:
            LLMAPIError: If API request fails
        """
        if not self.is_initialized() or self.provider is None:
            raise LLMAPIError("LLM client not initialized. Configure a valid provider and API key")
        
        try:
            logger.debug(f"Sending request to LLM: {prompt[:100]}...")
            response = self.provider.generate(prompt)
            if not response.success:
                raise LLMAPIError(response.error or "Generation failed")
            return response.content
        except Exception as e:
            logger.error(f"LLM API error: {str(e)}")
            raise LLMAPIError(f"Failed to generate content: {str(e)}") from e
    
    def generate(self, prompt: str, model_override: Optional[str] = None) -> LLMResponse:
        """
        Generate a response from the LLM.
        
        Args:
            prompt: Input prompt for generation
            model_override: Optional model name to override default
            
        Returns:
            LLMResponse with generated content
            
        Example:
            >>> client = LLMClient()
            >>> response = client.generate("Explain machine learning")
            >>> print(response.content)
        """
        llm_request = LLMRequest(
            prompt=prompt,
            model=model_override,
            temperature=self.config.llm_temperature,
            max_tokens=self.config.llm_max_tokens,
        )
        
        try:
            logger.info("Generating response from LLM")
            
            # Generate content
            content = self._make_request(prompt)
            
            logger.info("Response generated successfully")
            
            return LLMResponse(
                content=content,
                model=model_override or self.config.llm_model,
                success=True,
                metadata={
                    "temperature": self.config.llm_temperature,
                    "max_tokens": self.config.llm_max_tokens,
                    "provider": self.provider_name,
                },
            )
            
        except LLMAPIError as e:
            logger.error(f"LLM generation failed: {str(e)}")
            return LLMResponse(
                content="",
                model=model_override or self.config.llm_model,
                success=False,
                error=str(e),
            )
        except Exception as e:
            logger.error(f"Unexpected error in generate: {str(e)}")
            return LLMResponse(
                content="",
                model=model_override or self.config.llm_model,
                success=False,
                error=f"Unexpected error: {str(e)}",
            )
    
    def generate_with_system_prompt(
        self,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMResponse:
        """
        Generate response with system prompt.
        
        Args:
            system_prompt: System instructions/role definition
            user_prompt: User's actual prompt
            
        Returns:
            LLMResponse with generated content
            
        Example:
            >>> client = LLMClient()
            >>> system = "You are a helpful assistant"
            >>> user = "What is the capital of France?"
            >>> response = client.generate_with_system_prompt(system, user)
        """
        combined_prompt = f"{system_prompt}\n\nUser Query:\n{user_prompt}"
        return self.generate(combined_prompt)
    
    def generate_using_template(
        self,
        template_name: str,
        user_prompt: str,
    ) -> LLMResponse:
        """
        Generate response using a prompt template.
        
        Args:
            template_name: Name of prompt template (e.g., 'reasoning')
            user_prompt: User's prompt/query
            
        Returns:
            LLMResponse with generated content
            
        Raises:
            KeyError: If template name not found
            
        Example:
            >>> client = LLMClient()
            >>> response = client.generate_using_template("reasoning", "Is this a good idea?")
        """
        try:
            system_prompt = get_prompt(template_name)
            logger.info(f"Using template: {template_name}")
            return self.generate_with_system_prompt(system_prompt, user_prompt)
        except KeyError as e:
            logger.error(f"Template not found: {template_name}")
            raise
    
    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: Optional[str] = None,
    ) -> T:
        """
        Generate structured response matching schema.
        
        This method attempts to generate a response that can be parsed
        into the specified Pydantic model.
        
        Args:
            prompt: Input prompt
            response_schema: Pydantic model class for response
            system_prompt: Optional system instructions
            
        Returns:
            Instance of response_schema with generated content
            
        Example:
            >>> from llm.schemas import AnalysisResponse
            >>> client = LLMClient()
            >>> response = client.generate_structured(
            ...     "Analyze this topic",
            ...     AnalysisResponse
            ... )
        """
        try:
            logger.info(f"Generating structured response: {response_schema.__name__}")
            
            # Generate with schema instructions
            schema_instructions = f"""
            Generate a response in JSON format matching this schema:
            {response_schema.model_json_schema()}
            
            Ensure all required fields are present.
            """
            
            full_prompt = (
                f"{system_prompt}\n\n{schema_instructions}\n\nQuery: {prompt}"
                if system_prompt
                else f"{schema_instructions}\n\nQuery: {prompt}"
            )
            
            if self.provider is not None and self.provider.initialized:
                return self.provider.generate_structured(full_prompt, response_schema, system_prompt)

            response = self.generate(full_prompt)
            
            if not response.success:
                logger.error(f"Failed to generate structured response: {response.error}")
                raise LLMAPIError(response.error or "Generation failed")
            
            # Parse response into schema
            try:
                import json
                import re
                
                # Extract JSON from response
                json_match = re.search(r"\{.*\}", response.content, re.DOTALL)
                if not json_match:
                    raise ValueError("No JSON found in response")
                
                json_str = json_match.group(0)
                json_data = json.loads(json_str)
                
                structured_response = response_schema(**json_data)
                logger.info("Structured response generated successfully")
                return structured_response
                
            except Exception as e:
                logger.error(f"Failed to parse structured response: {str(e)}")
                raise ValueError(f"Invalid response format: {str(e)}") from e
                
        except Exception as e:
            logger.error(f"Error in generate_structured: {str(e)}")
            raise
    
    def get_model_info(self) -> dict[str, Any]:
        """
        Get information about the current model.
        
        Returns:
            Dictionary with model information
        """
        if not self.is_initialized():
            return {"status": "not_initialized"}
        
        return {
            "model": self.config.llm_model,
            "provider": self.provider_name,
            "temperature": self.config.llm_temperature,
            "max_tokens": self.config.llm_max_tokens,
            "timeout": self.config.llm_timeout,
            "max_retries": self.config.llm_max_retries,
            "gemini_api_key_configured": bool(self.config.gemini_api_key),
            "groq_api_key_configured": bool(self.config.groq_api_key),
        }
