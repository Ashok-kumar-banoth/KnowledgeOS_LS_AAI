"""Reasoning agent for context-aware analysis generation."""

from typing import Any

from agents.base_agent import BaseAgent
from utils.logger import logger


class ReasoningAgent(BaseAgent):
    """Agent responsible for generating reasoning output from context."""

    def __init__(self):
        super().__init__(name="reasoning_agent")

    def run_with_context(self, query: str, context: str) -> dict[str, Any]:
        """Generate a reasoning-oriented response from query and context."""
        self.validate_input(query)

        if self.llm_client is None or not self.llm_client.is_initialized():
            raise RuntimeError("ReasoningAgent LLM client not initialized")

        logger.info("ReasoningAgent: generating reasoning output")
        prompt = (
            "Use the provided context to reason about the user query. "
            "Highlight assumptions and keep conclusions evidence-grounded.\n\n"
            f"Context:\n{context or '[No context retrieved]'}\n\n"
            f"Query:\n{query}"
        )

        response = self.llm_client.generate_using_template("reasoning", prompt)
        if not response.success:
            raise RuntimeError(response.error or "Reasoning generation failed")

        return {
            "analysis": response.content,
            "used_context": bool(context),
        }

    def run(self, query: str) -> dict[str, Any]:
        """Run reasoning with empty context (fallback interface)."""
        return self.run_with_context(query=query, context="")
