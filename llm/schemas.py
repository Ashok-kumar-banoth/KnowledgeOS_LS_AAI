"""
Data schemas for LLM interactions.

Defines Pydantic models for LLM requests, responses, and structured outputs.
These schemas ensure type-safe communication with LLM models.
"""

from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict, Field


class LLMRequest(BaseModel):
    """
    Represents a single request to the LLM.
    
    Attributes:
        prompt: The input prompt or question
        model: Optional model override
        temperature: Controls randomness (0.0 = deterministic, 1.0 = random)
        max_tokens: Maximum tokens in response
    """
    
    prompt: str = Field(..., description="Input prompt for the LLM")
    model: Optional[str] = Field(None, description="Model to use (overrides default)")
    temperature: Optional[float] = Field(None, description="Temperature for generation")
    max_tokens: Optional[int] = Field(None, description="Maximum tokens in response")


class LLMResponse(BaseModel):
    """
    Represents a response from the LLM.
    
    Attributes:
        content: The generated text response
        model: The model that generated the response
        stop_reason: Reason for stopping generation
        metadata: Additional metadata about the response
        error: Error message if generation failed
        success: Whether the request was successful
    """
    
    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "content": "This is a sample response from the LLM.",
                "model": "gemini-3.5-flash-lite",
                "stop_reason": "stop",
                "metadata": {"tokens_used": 150},
                "error": None,
                "success": True
            }
        }
    )
    
    content: str = Field(..., description="Generated response content")
    model: str = Field(..., description="Model used for generation")
    stop_reason: Optional[str] = Field(None, description="Reason for stopping")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Additional metadata")
    error: Optional[str] = Field(None, description="Error message if failed")
    success: bool = Field(True, description="Whether the request succeeded")


class StructuredLLMResponse(BaseModel):
    """
    Base class for structured LLM responses.
    
    Extend this class to create domain-specific response schemas.
    This allows type-safe handling of LLM outputs.
    
    Attributes:
        reasoning: Optional reasoning or explanation
        metadata: Additional metadata
    """
    
    reasoning: Optional[str] = Field(None, description="Reasoning behind the response")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Response metadata")


class AnalysisResponse(StructuredLLMResponse):
    """
    Structured response for analysis tasks.
    
    Attributes:
        summary: Brief summary of analysis
        key_points: Important points from analysis
        confidence: Confidence level (0.0 to 1.0)
    """
    
    summary: str = Field(..., description="Summary of analysis")
    key_points: list[str] = Field(default_factory=list, description="Key points")
    confidence: float = Field(0.5, description="Confidence level (0.0-1.0)")


class DecisionResponse(StructuredLLMResponse):
    """
    Structured response for decision-making tasks.
    
    Attributes:
        decision: The recommended decision or action
        justification: Why this decision was recommended
        alternatives: Alternative options considered
        confidence: Confidence in the decision
    """
    
    decision: str = Field(..., description="Recommended decision")
    justification: str = Field(..., description="Reasoning for the decision")
    alternatives: list[str] = Field(default_factory=list, description="Alternative options")
    confidence: float = Field(0.5, description="Confidence level")


class GenerationResponse(StructuredLLMResponse):
    """
    Structured response for content generation tasks.
    
    Attributes:
        content: Generated content
        title: Optional title for the content
        format: Format of the generated content (text, code, etc.)
    """
    
    content: str = Field(..., description="Generated content")
    title: Optional[str] = Field(None, description="Optional title")
    format: str = Field("text", description="Format of content")


class AgentResponse(StructuredLLMResponse):
    """
    Structured response from an AI agent.
    
    Attributes:
        answer: The agent's answer or response to the user query
        sources: List of source documents or references used
        confidence: Confidence level of the answer (0.0 to 1.0)
        metadata: Additional metadata (query time, documents retrieved, etc.)
    """
    
    answer: str = Field(..., description="The agent's answer to the query")
    sources: list[str] = Field(default_factory=list, description="Sources used in answer")
    confidence: float = Field(0.5, description="Confidence level (0.0-1.0)")
    metadata: Dict[str, Any] = Field(
        default_factory=dict,
        description="Metadata (documents_retrieved, retrieval_time, etc.)"
    )


class LLMError(BaseModel):
    """
    Represents an error from LLM operations.
    
    Attributes:
        error_type: Type of error (API_ERROR, TIMEOUT, etc.)
        message: Human-readable error message
        details: Additional error details
        retryable: Whether the error is retryable
    """
    
    error_type: str = Field(..., description="Type of error")
    message: str = Field(..., description="Error message")
    details: Optional[Dict[str, Any]] = Field(None, description="Additional details")
    retryable: bool = Field(False, description="Whether error is retryable")
