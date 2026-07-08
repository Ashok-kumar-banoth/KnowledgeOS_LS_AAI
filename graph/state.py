"""Shared workflow state for the KnowledgeOS LangGraph engine."""

from typing import Any, NotRequired, TypedDict

from llm.schemas import AgentResponse


class AgentState(TypedDict):
    """State passed between graph nodes.

    Fields:
    - user_query: Original user input received by the workflow.
    - context: Retrieved context/documents used by the workflow.
    - agent_response: Structured response returned by the KnowledgeAgent.
    - next_action: Routing hint for edge decisions.
    - error: Error message if any step fails, otherwise None.
    - evaluation_result: EvaluationResult from evaluation node (Phase 9).
    - quality_score: Overall quality score (0.0-1.0).
    - agent_metrics: Detailed agent performance metrics.
    """

    user_query: str
    context: list[Any]
    agent_response: AgentResponse | None
    next_action: str
    error: str | None
    retrieved_documents: NotRequired[list[Any]]
    retrieval_output: NotRequired[dict[str, Any] | None]
    reasoning_output: NotRequired[dict[str, Any] | None]
    verification_output: NotRequired[dict[str, Any] | None]
    final_answer: NotRequired[str]
    supervisor_decision: NotRequired[dict[str, Any] | None]
    tool_request: NotRequired[dict[str, Any] | None]
    tool_result: NotRequired[dict[str, Any] | None]
    action_output: NotRequired[dict[str, Any] | None]
    conversation_id: NotRequired[str]
    memory_context: NotRequired[list[str]]
    previous_messages: NotRequired[list[dict[str, Any]]]
    evaluation_result: NotRequired[dict[str, Any] | None]
    quality_score: NotRequired[float]
    agent_metrics: NotRequired[dict[str, Any] | None]
