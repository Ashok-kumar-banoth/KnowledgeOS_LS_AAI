"""Base abstractions for LLM providers."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Optional, Type, TypeVar

from llm.schemas import LLMResponse, StructuredLLMResponse

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=StructuredLLMResponse)


class BaseLLMProvider(ABC):
    """Common interface for all LLM providers."""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None) -> None:
        self.api_key = api_key
        self.model_name = model_name
        self.initialized = False
        self.client: Any = None

    @abstractmethod
    def initialize(self) -> None:
        """Initialize the provider client."""

    @abstractmethod
    def generate(self, prompt: str) -> LLMResponse:
        """Generate a text response."""

    @abstractmethod
    def generate_structured(
        self,
        prompt: str,
        response_schema: Type[T],
        system_prompt: Optional[str] = None,
    ) -> T:
        """Generate a structured response using the given schema."""
