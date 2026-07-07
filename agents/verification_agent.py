"""Verification agent for evidence and confidence assessment."""

from typing import Any

from agents.base_agent import BaseAgent
from utils.logger import logger


class VerificationAgent(BaseAgent):
    """Agent responsible for verifying reasoning quality and confidence."""

    def __init__(self):
        super().__init__(name="verification_agent")

    def run_verification(
        self,
        query: str,
        reasoning_output: str,
        sources: list[str],
    ) -> dict[str, Any]:
        """Verify reasoning against available evidence and assign confidence."""
        self.validate_input(query)

        if self.llm_client is None or not self.llm_client.is_initialized():
            raise RuntimeError("VerificationAgent LLM client not initialized")

        logger.info("VerificationAgent: verifying reasoning output")
        prompt = (
            "Review the reasoning answer for factual grounding and consistency with evidence. "
            "Provide a brief verification summary and a confidence score between 0 and 1.\n\n"
            f"Query:\n{query}\n\n"
            f"Reasoning Output:\n{reasoning_output}\n\n"
            f"Sources:\n{sources}"
        )

        response = self.llm_client.generate_using_template("evaluation", prompt)
        if not response.success:
            raise RuntimeError(response.error or "Verification failed")

        confidence = 0.75 if sources else 0.55
        if "high confidence" in response.content.lower():
            confidence = 0.9
        elif "low confidence" in response.content.lower():
            confidence = 0.4

        return {
            "verification": response.content,
            "confidence": confidence,
            "source_count": len(sources),
        }

    def run(self, query: str) -> dict[str, Any]:
        """Run verification with minimal inputs (fallback interface)."""
        return self.run_verification(query=query, reasoning_output="", sources=[])
