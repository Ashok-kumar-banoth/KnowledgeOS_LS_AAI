"""Schemas for evaluation results and metrics."""

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class EvaluationResult(BaseModel):
    """Comprehensive evaluation result for a single workflow execution.

    Fields:
    - id: Unique evaluation identifier.
    - query: Original user query being evaluated.
    - response_score: Quality score of generated response (0.0-1.0).
    - retrieval_score: Quality score of retrieved context (0.0-1.0).
    - hallucination_score: Hallucination risk score (0.0-1.0, lower is better).
    - agent_score: Agent execution success score (0.0-1.0).
    - overall_score: Weighted average of all component scores (0.0-1.0).
    - timestamp: Evaluation timestamp in UTC.
    - metadata: Optional additional evaluation context.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    query: str
    response_score: float = Field(ge=0.0, le=1.0)
    retrieval_score: float = Field(ge=0.0, le=1.0)
    hallucination_score: float = Field(ge=0.0, le=1.0)
    agent_score: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


class ResponseMetrics(BaseModel):
    """Metrics for response quality evaluation.

    Fields:
    - relevance: How relevant answer is to query (0.0-1.0).
    - completeness: How complete the answer is (0.0-1.0).
    - clarity: How clear the answer is (0.0-1.0).
    - length_score: Appropriateness of response length (0.0-1.0).
    - grammar_score: Grammatical correctness (0.0-1.0).
    """

    relevance: float = Field(ge=0.0, le=1.0)
    completeness: float = Field(ge=0.0, le=1.0)
    clarity: float = Field(ge=0.0, le=1.0)
    length_score: float = Field(ge=0.0, le=1.0)
    grammar_score: float = Field(ge=0.0, le=1.0)


class RetrievalMetrics(BaseModel):
    """Metrics for retrieval quality evaluation.

    Fields:
    - context_relevance: Relevance of retrieved documents to query (0.0-1.0).
    - document_usefulness: Usefulness of documents for answering query (0.0-1.0).
    - document_count: Number of documents retrieved.
    - avg_relevance_score: Average relevance across all documents.
    """

    context_relevance: float = Field(ge=0.0, le=1.0)
    document_usefulness: float = Field(ge=0.0, le=1.0)
    document_count: int = Field(ge=0)
    avg_relevance_score: float = Field(ge=0.0, le=1.0)


class HallucinationMetrics(BaseModel):
    """Metrics for hallucination detection.

    Fields:
    - supported_ratio: Ratio of response supported by context (0.0-1.0).
    - hallucination_risk: Detected hallucination risk (0.0-1.0, lower is better).
    - unsupported_segments: List of response segments not supported by context.
    - confidence_score: Confidence in hallucination assessment (0.0-1.0).
    """

    supported_ratio: float = Field(ge=0.0, le=1.0)
    hallucination_risk: float = Field(ge=0.0, le=1.0)
    unsupported_segments: list[str] = Field(default_factory=list)
    confidence_score: float = Field(ge=0.0, le=1.0)


class AgentMetrics(BaseModel):
    """Metrics for agent execution performance.

    Fields:
    - supervisor_routing_success: Whether supervisor routed correctly (0.0-1.0).
    - agent_execution_success: Whether agent executed without error (0.0-1.0).
    - tool_success: Whether tools (if used) succeeded (0.0-1.0).
    - execution_time: Time taken for execution in seconds.
    - error_occurred: Whether an error occurred during execution.
    """

    supervisor_routing_success: float = Field(ge=0.0, le=1.0)
    agent_execution_success: float = Field(ge=0.0, le=1.0)
    tool_success: float = Field(ge=0.0, le=1.0)
    execution_time: float = Field(ge=0.0)
    error_occurred: bool = False
