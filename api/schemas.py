"""
API request and response schemas for KnowledgeOS.

Defines Pydantic models for all API endpoints.
"""

from typing import Any, Optional, List
from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    """Request schema for /query endpoint."""
    
    query: str = Field(..., min_length=1, max_length=5000, description="User query")
    conversation_id: Optional[str] = Field(None, description="Conversation ID for context tracking")
    include_sources: bool = Field(True, description="Include source documents in response")


class SourceItem(BaseModel):
    """Source document in response with richer retrieval metadata."""

    title: str = Field(..., description="Source title or filename")
    page: Optional[int] = Field(None, description="Page number when available")
    score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Retrieval similarity score")
    snippet: str = Field(..., description="Short excerpt from the retrieved content")
    content: Optional[str] = Field(None, description="Deprecated legacy field", exclude=True)
    relevance: Optional[float] = Field(None, ge=0.0, le=1.0, description="Deprecated alias for score", exclude=True)


class QueryResponse(BaseModel):
    """Response schema for /query endpoint."""
    
    answer: str = Field(..., description="Main response text")
    sources: List[SourceItem] = Field(default_factory=list, description="Retrieved source documents")
    quality_score: float = Field(..., ge=0.0, le=1.0, description="Evaluation quality score")
    execution_time: float = Field(..., description="Query execution time in seconds")
    conversation_id: str = Field(..., description="Conversation ID for tracking")
    metadata: dict = Field(default_factory=dict, description="Additional metadata")


class HealthStatus(BaseModel):
    """Response schema for /health endpoint."""
    
    status: str = Field(..., description="System status (healthy/degraded)")
    version: str = Field(..., description="Application version")
    services: dict = Field(default_factory=dict, description="Service-specific status")
    timestamp: str = Field(..., description="Timestamp in ISO format")


class EvaluationMetrics(BaseModel):
    """Evaluation statistics."""
    
    total_evaluations: int = Field(..., description="Total evaluations run")
    avg_quality_score: float = Field(..., ge=0.0, le=1.0, description="Average quality score")
    avg_response_score: float = Field(..., ge=0.0, le=1.0)
    avg_retrieval_score: float = Field(..., ge=0.0, le=1.0)
    avg_hallucination_risk: float = Field(..., ge=0.0, le=1.0)
    avg_agent_score: float = Field(..., ge=0.0, le=1.0)
    min_quality: float = Field(..., ge=0.0, le=1.0)
    max_quality: float = Field(..., ge=0.0, le=1.0)


class MetricsResponse(BaseModel):
    """Response schema for /metrics endpoint."""
    
    evaluation_metrics: EvaluationMetrics
    query_count: int = Field(..., description="Total queries processed")
    timestamp: str = Field(..., description="Timestamp in ISO format")


class ErrorResponse(BaseModel):
    """Error response schema."""
    
    detail: str = Field(..., description="Error message")
    error_type: str = Field(..., description="Error type")
    timestamp: str = Field(..., description="Timestamp in ISO format")
