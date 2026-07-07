"""
LLM Integration module for KnowledgeOS.

Provides the LLM abstraction layer for agent communication with language models.

This module centralizes:
- Model initialization and management
- Request/response handling
- Error handling and retries
- Prompt management
- Structured output schemas
"""

from llm.client import (
    LLMClient,
    LLMClientError,
    LLMInitializationError,
    LLMAPIError,
    LLMTimeoutError,
)

from llm.schemas import (
    LLMRequest,
    LLMResponse,
    StructuredLLMResponse,
    AnalysisResponse,
    DecisionResponse,
    GenerationResponse,
    LLMError,
)

from llm.prompts import (
    get_prompt,
    list_available_prompts,
    GENERAL_ASSISTANT_PROMPT,
    REASONING_PROMPT,
    SUPERVISOR_PROMPT,
)

# Default client instance
_default_client: LLMClient | None = None


def get_llm_client() -> LLMClient:
    """
    Get the default LLM client instance.
    
    Creates the client on first use (lazy initialization).
    
    Returns:
        LLMClient instance
        
    Example:
        >>> client = get_llm_client()
        >>> response = client.generate("What is AI?")
    """
    global _default_client
    if _default_client is None:
        _default_client = LLMClient()
    return _default_client


__all__ = [
    # Client
    "LLMClient",
    "get_llm_client",
    "LLMClientError",
    "LLMInitializationError",
    "LLMAPIError",
    "LLMTimeoutError",
    # Schemas
    "LLMRequest",
    "LLMResponse",
    "StructuredLLMResponse",
    "AnalysisResponse",
    "DecisionResponse",
    "GenerationResponse",
    "LLMError",
    # Prompts
    "get_prompt",
    "list_available_prompts",
    "GENERAL_ASSISTANT_PROMPT",
    "REASONING_PROMPT",
    "SUPERVISOR_PROMPT",
]
