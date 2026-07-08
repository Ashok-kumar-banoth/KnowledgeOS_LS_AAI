"""LangGraph nodes for KnowledgeOS orchestration workflows."""

from typing import Any, Optional

from agents.action_agent import ActionAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.reasoning_agent import ReasoningAgent
from agents.retrieval_agent import RetrievalAgent
from agents.supervisor_agent import SupervisorAgent
from agents.verification_agent import VerificationAgent
from graph.state import AgentState
from llm.schemas import AgentResponse
from utils.logger import logger


def input_node(state: AgentState) -> AgentState:
    """Validate incoming query and initialize routing state."""
    try:
        query = (state.get("user_query") or "").strip()

        logger.info("Input node: validating user query")

        if not query:
            raise ValueError("User query cannot be empty")

        state["user_query"] = query
        state["next_action"] = "knowledge_agent_node"
        state["error"] = None

        logger.info("Input node: query validated")
        return state

    except Exception as exc:
        logger.error(f"Input node failed: {exc}")
        state["error"] = str(exc)
        state["next_action"] = "response_node"
        return state


def knowledge_agent_node(
    state: AgentState,
    knowledge_agent: Optional[KnowledgeAgent] = None,
) -> AgentState:
    """Execute the existing KnowledgeAgent and store its response."""
    try:
        logger.info("Knowledge agent node: processing query")

        query = state.get("user_query", "")
        if not query:
            raise ValueError("Missing user query in state")

        agent = knowledge_agent
        if agent is None:
            raise RuntimeError("KnowledgeAgent instance is required")

        response = agent.run(query)
        state["agent_response"] = response
        state["next_action"] = "response_node"
        state["error"] = None

        logger.info("Knowledge agent node: response generated")
        return state

    except Exception as exc:
        logger.error(f"Knowledge agent node failed: {exc}")
        state["error"] = str(exc)
        state["next_action"] = "response_node"
        return state


def response_node(state: AgentState) -> AgentState:
    """Finalize workflow output state."""
    logger.info("Response node: preparing final output")
    state["next_action"] = "end"
    return state


def supervisor_node(
    state: AgentState,
    supervisor_agent: Optional[SupervisorAgent] = None,
) -> AgentState:
    """Analyze task and decide which downstream agents should run."""
    try:
        query = state.get("user_query", "")
        if not query:
            raise ValueError("Missing user query in state")

        if supervisor_agent is None:
            raise RuntimeError("SupervisorAgent instance is required")

        logger.info("Supervisor node: analyzing task")
        decision = supervisor_agent.run(query)

        state["supervisor_decision"] = decision
        state["next_action"] = "parallel_agents"
        state["error"] = None

        return state

    except Exception as exc:
        logger.error(f"Supervisor node failed: {exc}")
        state["error"] = str(exc)
        state["next_action"] = "response_node"
        return state


def retrieval_agent_node(
    state: AgentState,
    retrieval_agent: Optional[RetrievalAgent] = None,
) -> AgentState:
    """Run retrieval agent when selected by supervisor decision."""
    try:
        decision = state.get("supervisor_decision") or {}
        selected = decision.get("selected_agents", [])
        if "retrieval_agent_node" not in selected:
            logger.info("Retrieval node: skipped by supervisor")
            return {}

        if retrieval_agent is None:
            raise RuntimeError("RetrievalAgent instance is required")

        query = state.get("user_query", "")
        result = retrieval_agent.run(query)

        retrieval_output = {
            "sources": result.get("sources", []),
            "context": result.get("context", ""),
            "count": result.get("count", 0),
        }

        logger.info(
            f"Retrieval node: retrieved {retrieval_output['count']} documents"
        )
        return {
            "retrieved_documents": result.get("documents", []),
            "context": result.get("documents", []),
            "retrieval_output": retrieval_output,
        }

    except Exception as exc:
        logger.error(f"Retrieval node failed: {exc}")
        return {
            "retrieval_output": {
                "sources": [],
                "context": "",
                "count": 0,
                "error": str(exc),
            }
        }


def reasoning_agent_node(
    state: AgentState,
    reasoning_agent: Optional[ReasoningAgent] = None,
) -> AgentState:
    """Run reasoning agent using retrieved context when available."""
    try:
        decision = state.get("supervisor_decision") or {}
        selected = decision.get("selected_agents", [])
        if "reasoning_agent_node" not in selected:
            logger.info("Reasoning node: skipped by supervisor")
            return {}

        if reasoning_agent is None:
            raise RuntimeError("ReasoningAgent instance is required")

        query = state.get("user_query", "")
        retrieval_output = state.get("retrieval_output") or {}
        context_text = retrieval_output.get("context", "")

        result = reasoning_agent.run_with_context(query, context=context_text)

        logger.info("Reasoning node: reasoning output created")
        return {
            "reasoning_output": result,
        }

    except Exception as exc:
        logger.error(f"Reasoning node failed: {exc}")
        return {
            "reasoning_output": {
                "analysis": "",
                "used_context": False,
                "error": str(exc),
            }
        }


def verification_agent_node(
    state: AgentState,
    verification_agent: Optional[VerificationAgent] = None,
) -> AgentState:
    """Run verification agent on reasoning output and evidence."""
    try:
        decision = state.get("supervisor_decision") or {}
        selected = decision.get("selected_agents", [])
        if "verification_agent_node" not in selected:
            logger.info("Verification node: skipped by supervisor")
            return {}

        if verification_agent is None:
            raise RuntimeError("VerificationAgent instance is required")

        query = state.get("user_query", "")
        reasoning_output = (state.get("reasoning_output") or {}).get("analysis", "")
        sources = (state.get("retrieval_output") or {}).get("sources", [])

        result = verification_agent.run_verification(
            query=query,
            reasoning_output=reasoning_output,
            sources=sources,
        )

        logger.info("Verification node: verification output created")
        return {
            "verification_output": result,
        }

    except Exception as exc:
        logger.error(f"Verification node failed: {exc}")
        return {
            "verification_output": {
                "verification": "",
                "confidence": 0.0,
                "source_count": 0,
                "error": str(exc),
            }
        }


def aggregator_node(state: AgentState) -> AgentState:
    """Aggregate parallel agent outputs into a final answer payload."""
    logger.info("Aggregator node: combining agent outputs")

    retrieval_output = state.get("retrieval_output") or {}
    reasoning_output = state.get("reasoning_output") or {}
    verification_output = state.get("verification_output") or {}
    action_output = state.get("action_output") or {}

    branch_errors = [
        retrieval_output.get("error"),
        reasoning_output.get("error"),
        verification_output.get("error"),
        action_output.get("error"),
    ]
    branch_errors = [err for err in branch_errors if err]

    reasoning_text = reasoning_output.get("analysis")
    if not reasoning_text:
        reasoning_text = "No reasoning output available for this query."

    sources = retrieval_output.get("sources", [])
    confidence = float(verification_output.get("confidence", 0.6))

    final_answer = reasoning_text
    state["final_answer"] = final_answer
    state["agent_response"] = AgentResponse(
        answer=final_answer,
        sources=sources,
        confidence=confidence,
        metadata={
            "retrieval_output": retrieval_output,
            "reasoning_output": reasoning_output,
            "verification_output": verification_output,
            "action_output": action_output,
        },
    )
    if branch_errors:
        state["error"] = "; ".join(branch_errors)
    state["next_action"] = "response_node"

    return state


def evaluation_node(state: AgentState) -> AgentState:
    """Evaluate response quality and agent performance (Phase 9).

    Runs after aggregator to provide comprehensive quality metrics:
    - Response quality
    - Retrieval quality
    - Hallucination risk
    - Agent performance

    Updates state with evaluation result and quality score.
    """
    try:
        from evaluation import EvaluationManager

        logger.info("Evaluation node: computing quality metrics")

        # Initialize evaluator
        evaluator = EvaluationManager()

        query = state.get("user_query", "")
        response = state.get("final_answer", "")
        retrieved_docs = state.get("retrieved_documents", [])
        execution_time = state.get("execution_time", 0.0)

        # Perform comprehensive evaluation
        result = evaluator.evaluate(
            query=query,
            response=response,
            context_docs=retrieved_docs,
            state=state,
            execution_time=execution_time,
        )

        # Update state with evaluation results
        state["evaluation_result"] = {
            "id": result.id,
            "response_score": result.response_score,
            "retrieval_score": result.retrieval_score,
            "hallucination_score": result.hallucination_score,
            "agent_score": result.agent_score,
            "overall_score": result.overall_score,
            "metadata": result.metadata,
        }
        state["quality_score"] = result.overall_score

        # Extract agent metrics
        agent_metrics = result.metadata.get("agent_metrics", {})
        state["agent_metrics"] = agent_metrics

        logger.info(
            f"Evaluation node: quality_score={result.overall_score:.2f}, "
            f"hallucination_risk={result.hallucination_score:.2f}"
        )

        state["next_action"] = "response_node"
        return state

    except Exception as exc:
        logger.error(f"Evaluation node failed: {exc}")
        # If evaluation fails, continue with default scores
        state["evaluation_result"] = {
            "error": str(exc),
            "overall_score": 0.5,
        }
        state["quality_score"] = 0.5
        state["next_action"] = "response_node"
        return state


def _build_tool_request(state: AgentState) -> dict[str, Any]:
    """Build a simple tool request from state for MCP-ready action execution."""
    existing_request = state.get("tool_request")
    if isinstance(existing_request, dict):
        return existing_request

    query = (state.get("user_query") or "").lower()

    if any(token in query for token in ("save", "report", "write")):
        return {
            "tool_name": "file_tool",
            "action": "report",
            "title": "KnowledgeOS Action Report",
            "body": state.get("final_answer") or (state.get("reasoning_output") or {}).get("analysis", ""),
        }

    if any(token in query for token in ("store", "database", "record")):
        return {
            "tool_name": "database_tool",
            "action": "insert",
            "key": "latest_query",
            "value": state.get("user_query", ""),
        }

    return {
        "tool_name": "search_tool",
        "action": "search",
        "query": state.get("user_query", ""),
    }


def action_agent_node(
    state: AgentState,
    action_agent: Optional[ActionAgent] = None,
) -> AgentState:
    """Execute tool-calling step after agent processing and before aggregation."""
    try:
        if action_agent is None:
            logger.info("Action node: no action agent configured, skipping")
            return {
                "action_output": {"success": True, "skipped": True},
                "tool_request": None,
                "tool_result": None,
            }

        tool_request = _build_tool_request(state)
        conversation_id = state.get("conversation_id", "default")
        logger.info("Action node: executing action request via ActionAgent")
        action_output = action_agent.run(tool_request, conversation_id=conversation_id)

        return {
            "tool_request": action_output.get("tool_request", tool_request),
            "tool_result": action_output.get("tool_result"),
            "action_output": action_output,
        }

    except Exception as exc:
        logger.error(f"Action node failed: {exc}")
        return {
            "action_output": {
                "success": False,
                "error": str(exc),
            },
            "tool_request": None,
            "tool_result": None,
        }
