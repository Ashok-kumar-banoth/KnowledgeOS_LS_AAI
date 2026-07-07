"""Supervisor agent for routing multi-agent workflow execution."""

from typing import Any

from agents.base_agent import BaseAgent
from utils.logger import logger


class SupervisorAgent(BaseAgent):
    """Supervises task analysis and downstream agent selection."""

    def __init__(self):
        super().__init__(name="supervisor_agent")

    def analyze_task(self, query: str) -> dict[str, Any]:
        """Analyze query intent and infer required workflow capabilities."""
        self.validate_input(query)

        lowered = query.lower()
        requires_retrieval = any(
            token in lowered for token in ("what", "who", "when", "where", "cite", "source")
        )
        requires_reasoning = any(
            token in lowered for token in ("why", "how", "analyze", "compare", "explain")
        )

        if self.llm_client is not None and self.llm_client.is_initialized():
            prompt = (
                "Classify this user query for a multi-agent workflow and indicate if it needs "
                "retrieval and reasoning. Return concise text.\n\n"
                f"Query: {query}"
            )
            llm_result = self.llm_client.generate_using_template("reasoning", prompt)
            if llm_result.success:
                content = llm_result.content.lower()
                requires_retrieval = requires_retrieval or "retrieval" in content
                requires_reasoning = requires_reasoning or "reason" in content

        return {
            "requires_retrieval": requires_retrieval,
            "requires_reasoning": requires_reasoning,
            "requires_verification": True,
            "query_type": "knowledge" if requires_retrieval else "analysis",
        }

    def decide_next_agents(self, analysis: dict[str, Any]) -> list[str]:
        """Convert analyzed task profile into target agent nodes."""
        selected: list[str] = []

        if analysis.get("requires_retrieval", False):
            selected.append("retrieval_agent_node")

        if analysis.get("requires_reasoning", True):
            selected.append("reasoning_agent_node")

        if analysis.get("requires_verification", True):
            selected.append("verification_agent_node")

        if not selected:
            selected.append("reasoning_agent_node")
            selected.append("verification_agent_node")

        return selected

    def run(self, query: str) -> dict[str, Any]:
        """Analyze task and return workflow routing decision."""
        logger.info("SupervisorAgent: analyzing task")
        analysis = self.analyze_task(query)
        selected_agents = self.decide_next_agents(analysis)
        decision = {
            "analysis": analysis,
            "selected_agents": selected_agents,
        }
        logger.info(
            "SupervisorAgent: selected agents %s",
            ", ".join(selected_agents),
        )
        return decision
