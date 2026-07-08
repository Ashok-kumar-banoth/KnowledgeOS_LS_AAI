"""Evaluation framework for KnowledgeOS.

Provides comprehensive evaluation of agent responses, retrieval quality,
hallucination detection, and overall system reliability.

Example:
    from evaluation import EvaluationManager
    from evaluation.storage import EvaluationStorage

    # Initialize evaluation
    storage = EvaluationStorage()
    evaluator = EvaluationManager(storage=storage)

    # Evaluate workflow output
    result = evaluator.evaluate(
        query="What is RAG?",
        response="RAG combines retrieval and generation...",
        context_docs=["Document 1", "Document 2"],
        state={...}
    )

    # Generate report
    evaluator.generate_report()
"""

from evaluation.agent_evaluator import AgentEvaluator
from evaluation.hallucination import HallucinationDetector
from evaluation.reporter import EvaluationReporter
from evaluation.response_evaluator import ResponseEvaluator
from evaluation.retrieval_evaluator import RetrievalEvaluator
from evaluation.schemas import (
    AgentMetrics,
    EvaluationResult,
    HallucinationMetrics,
    ResponseMetrics,
    RetrievalMetrics,
)
from evaluation.storage import EvaluationStorage

__all__ = [
    "EvaluationResult",
    "ResponseMetrics",
    "RetrievalMetrics",
    "HallucinationMetrics",
    "AgentMetrics",
    "ResponseEvaluator",
    "RetrievalEvaluator",
    "HallucinationDetector",
    "AgentEvaluator",
    "EvaluationStorage",
    "EvaluationReporter",
    "EvaluationManager",
]


class EvaluationManager:
    """Unified evaluation interface coordinating all evaluators."""

    def __init__(self, storage: EvaluationStorage | None = None):
        """Initialize evaluation manager with shared storage.

        Args:
            storage: Shared EvaluationStorage instance.
        """
        self.storage = storage or EvaluationStorage()
        self.response_evaluator = ResponseEvaluator()
        self.retrieval_evaluator = RetrievalEvaluator()
        self.hallucination_detector = HallucinationDetector()
        self.agent_evaluator = AgentEvaluator()
        self.reporter = EvaluationReporter(storage=self.storage)

    def evaluate(
        self,
        query: str,
        response: str,
        context_docs: list | None = None,
        state: dict | None = None,
        execution_time: float = 0.0,
    ) -> EvaluationResult:
        """Perform comprehensive evaluation of agent execution.

        Evaluates response quality, retrieval quality, hallucination risk,
        and agent execution performance. Stores result and returns comprehensive
        evaluation.

        Args:
            query: Original user query.
            response: Generated response.
            context_docs: Retrieved context documents.
            state: Workflow execution state.
            execution_time: Time taken for execution.

        Returns:
            Comprehensive EvaluationResult.
        """
        # Evaluate components
        response_metrics = self.response_evaluator.evaluate(query, response)
        response_score = self.response_evaluator.compute_score(response_metrics)

        retrieval_metrics = self.retrieval_evaluator.evaluate(query, context_docs)
        retrieval_score = self.retrieval_evaluator.compute_score(retrieval_metrics)

        hallucination_metrics = self.hallucination_detector.evaluate(response, context_docs)
        hallucination_score = self.hallucination_detector.compute_score(hallucination_metrics)

        agent_metrics = self.agent_evaluator.evaluate(state or {}, execution_time)
        agent_score = self.agent_evaluator.compute_score(agent_metrics)

        # Compute overall score
        from evaluation.metrics import compute_overall_score

        overall_score = compute_overall_score(
            response_score, retrieval_score, hallucination_score, agent_score
        )

        # Create result
        result = EvaluationResult(
            query=query,
            response_score=response_score,
            retrieval_score=retrieval_score,
            hallucination_score=hallucination_score,
            agent_score=agent_score,
            overall_score=overall_score,
            metadata={
                "response_metrics": response_metrics.model_dump(),
                "retrieval_metrics": retrieval_metrics.model_dump(),
                "hallucination_metrics": hallucination_metrics.model_dump(),
                "agent_metrics": agent_metrics.model_dump(),
                "execution_time": execution_time,
            },
        )

        # Store result
        self.storage.save_result(result)

        return result

    def generate_report(self, output_path: str = "./data/evaluation_report.json") -> bool:
        """Generate comprehensive evaluation report.

        Args:
            output_path: Path to write report JSON.

        Returns:
            True if successful.
        """
        return self.reporter.generate_report(output_path)

    def get_statistics(self) -> dict:
        """Get aggregate evaluation statistics.

        Returns:
            Dictionary with statistics.
        """
        return self.storage.get_statistics()
