"""Agent execution performance evaluation."""

from typing import Any

from evaluation.schemas import AgentMetrics
from utils.logger import logger


class AgentEvaluator:
    """Evaluate agent execution success and performance."""

    def evaluate(
        self,
        state: dict[str, Any],
        execution_time: float = 0.0,
    ) -> AgentMetrics:
        """Evaluate agent execution based on workflow state.

        Factors:
        - Supervisor routing: Did supervisor make appropriate routing decision?
        - Agent execution: Did agents execute without error?
        - Tool success: Did any tools execute successfully?

        Args:
            state: Workflow state dictionary.
            execution_time: Time taken for execution in seconds.

        Returns:
            AgentMetrics with performance scores.
        """
        logger.info("AgentEvaluator: evaluating agent execution")

        try:
            # Check supervisor routing
            supervisor_decision = state.get("supervisor_decision") or {}
            routing_success = self._evaluate_supervisor_routing(supervisor_decision, state)

            # Check agent execution
            agent_success = self._evaluate_agent_execution(state)

            # Check tool success
            tool_success = self._evaluate_tool_success(state)

            # Check for errors
            error_occurred = bool(state.get("error"))

            metrics = AgentMetrics(
                supervisor_routing_success=routing_success,
                agent_execution_success=agent_success,
                tool_success=tool_success,
                execution_time=execution_time,
                error_occurred=error_occurred,
            )

            logger.info(
                f"AgentEvaluator: metrics computed - "
                f"routing={routing_success:.2f}, execution={agent_success:.2f}, "
                f"tools={tool_success:.2f}, time={execution_time:.2f}s, error={error_occurred}"
            )

            return metrics

        except Exception as exc:
            logger.error(f"AgentEvaluator: evaluation failed: {exc}")
            return AgentMetrics(
                supervisor_routing_success=0.5,
                agent_execution_success=0.5,
                tool_success=0.5,
                execution_time=execution_time,
                error_occurred=True,
            )

    def compute_score(self, metrics: AgentMetrics) -> float:
        """Combine agent metrics into single execution quality score.

        Weights:
        - Agent execution success: 40%
        - Supervisor routing: 30%
        - Tool success: 20%
        - Execution time efficiency: 10%

        Returns: Score 0.0-1.0.
        """
        # Execution time efficiency (penalty for very slow execution)
        time_score = 1.0
        if metrics.execution_time > 30:
            time_score = 0.3
        elif metrics.execution_time > 10:
            time_score = 0.6
        elif metrics.execution_time > 5:
            time_score = 0.8

        # Penalty if error occurred
        error_penalty = 0.0 if not metrics.error_occurred else 0.15

        score = (
            0.40 * metrics.agent_execution_success
            + 0.30 * metrics.supervisor_routing_success
            + 0.20 * metrics.tool_success
            + 0.10 * time_score
        ) - error_penalty

        return min(1.0, max(0.0, score))

    @staticmethod
    def _evaluate_supervisor_routing(supervisor_decision: dict[str, Any], state: dict[str, Any]) -> float:
        """Evaluate whether supervisor made appropriate routing.

        Returns: Score 0.0-1.0.
        """
        if not supervisor_decision:
            return 0.7  # Neutral if no supervisor involved

        # Check if routing decision exists and has rationale
        routing = supervisor_decision.get("routing")
        confidence = supervisor_decision.get("confidence", 0.5)

        if not routing:
            return 0.3  # Poor score if no routing decided

        # Check if the chosen agent executed successfully
        agent_output = state.get(f"{routing}_output") or {}
        if agent_output.get("error"):
            return 0.4  # Routed to failed agent

        # Score based on confidence and successful execution
        return min(1.0, confidence)

    @staticmethod
    def _evaluate_agent_execution(state: dict[str, Any]) -> float:
        """Evaluate whether agents executed without error.

        Returns: Score 0.0-1.0.
        """
        # Check main output areas
        errors = []

        # Check retrieval
        retrieval_output = state.get("retrieval_output") or {}
        if retrieval_output.get("error"):
            errors.append("retrieval")

        # Check reasoning
        reasoning_output = state.get("reasoning_output") or {}
        if reasoning_output.get("error"):
            errors.append("reasoning")

        # Check verification
        verification_output = state.get("verification_output") or {}
        if verification_output.get("error"):
            errors.append("verification")

        # Check action
        action_output = state.get("action_output") or {}
        if action_output.get("error"):
            errors.append("action")

        # Check if we have any successful output
        if state.get("final_answer") or state.get("agent_response"):
            # At least one successful execution
            success_rate = 1.0 - (len(errors) / 4)
            return max(0.4, success_rate)

        return 0.3 if errors else 0.7

    @staticmethod
    def _evaluate_tool_success(state: dict[str, Any]) -> float:
        """Evaluate tool execution success.

        Returns: Score 0.0-1.0.
        """
        tool_request = state.get("tool_request")
        tool_result = state.get("tool_result")

        # No tools used
        if not tool_request:
            return 1.0  # Success if not used

        # Tool was requested but no result
        if not tool_result:
            return 0.3

        # Check if result indicates success
        if isinstance(tool_result, dict):
            if tool_result.get("error"):
                return 0.2
            if tool_result.get("status") == "success":
                return 1.0

        # Tool executed and returned something
        return 0.8
