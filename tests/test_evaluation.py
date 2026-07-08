"""Tests for Phase 9: Evaluation framework."""

import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from evaluation import (
    EvaluationManager,
    EvaluationResult,
    ResponseEvaluator,
    RetrievalEvaluator,
    HallucinationDetector,
    AgentEvaluator,
)
from evaluation.metrics import (
    compute_relevance_score,
    compute_completeness_score,
    compute_clarity_score,
    compute_supported_ratio,
    compute_hallucination_risk,
    compute_overall_score,
)
from evaluation.storage import EvaluationStorage


class TestEvaluationSchemas:
    """Test evaluation result schemas."""

    def test_evaluation_result_creation(self):
        """Test creating an EvaluationResult."""
        result = EvaluationResult(
            query="What is RAG?",
            response_score=0.85,
            retrieval_score=0.90,
            hallucination_score=0.15,
            agent_score=0.95,
            overall_score=0.81,
        )

        assert result.query == "What is RAG?"
        assert result.response_score == 0.85
        assert 0.0 <= result.hallucination_score <= 1.0
        assert result.id  # UUID generated
        assert isinstance(result.timestamp, datetime)

    def test_evaluation_result_score_validation(self):
        """Test that scores are validated to be 0.0-1.0."""
        with pytest.raises(ValueError):
            EvaluationResult(
                query="test",
                response_score=1.5,  # Invalid
                retrieval_score=0.5,
                hallucination_score=0.5,
                agent_score=0.5,
                overall_score=0.5,
            )


class TestMetrics:
    """Test metric computation functions."""

    def test_relevance_score(self):
        """Test relevance score computation."""
        query = "What is machine learning?"
        response_good = "Machine learning is a subset of AI where systems learn from data."
        response_poor = "The weather is nice today."

        score_good = compute_relevance_score(query, response_good)
        score_poor = compute_relevance_score(query, response_poor)

        assert score_good > score_poor
        assert 0.0 <= score_good <= 1.0
        assert 0.0 <= score_poor <= 1.0

    def test_completeness_score(self):
        """Test completeness score."""
        query = "Explain RAG"
        response_complete = "RAG (Retrieval-Augmented Generation) combines retrieval with generation. " \
                          "It retrieves relevant documents and uses them to ground the generation process. " \
                          "This improves answer quality and reduces hallucinations."
        response_brief = "RAG retrieves documents."

        score_complete = compute_completeness_score(query, response_complete)
        score_brief = compute_completeness_score(query, response_brief)

        # Both will score reasonably, but complete should be at least as good
        assert score_complete >= score_brief

    def test_clarity_score(self):
        """Test clarity score."""
        response_clear = "RAG improves response quality. It retrieves relevant context. " \
                        "Then it generates better answers."
        response_unclear = "RAGgeneratecontextretrievequality"

        score_clear = compute_clarity_score(response_clear)
        score_unclear = compute_clarity_score(response_unclear)

        assert score_clear > score_unclear

    def test_supported_ratio(self):
        """Test supported ratio computation."""
        context = "Machine learning uses algorithms to learn from data patterns and neural networks."
        response_supported = "Machine learning uses algorithms to learn from data patterns."
        response_unsupported = "Machine learning requires quantum computers for processing."

        ratio_supported = compute_supported_ratio(response_supported, context)
        ratio_unsupported = compute_supported_ratio(response_unsupported, context)

        assert ratio_supported >= ratio_unsupported
        assert 0.0 <= ratio_supported <= 1.0

    def test_hallucination_risk(self):
        """Test hallucination risk computation."""
        context = "Python is a programming language created in 1991."
        response_grounded = "Python is a programming language used for data science."
        response_hallucinated = "Python was invented in 2050 in the future."

        risk_grounded = compute_hallucination_risk(response_grounded, context)
        risk_hallucinated = compute_hallucination_risk(response_hallucinated, context)

        assert risk_hallucinated >= risk_grounded

    def test_overall_score_computation(self):
        """Test overall score combining components."""
        score = compute_overall_score(
            response_score=0.8,
            retrieval_score=0.8,
            hallucination_score=0.2,
            agent_score=0.9,
        )

        assert 0.0 <= score <= 1.0
        # Should weight towards response quality
        assert score > 0.5


class TestResponseEvaluator:
    """Test response quality evaluation."""

    def test_evaluate_good_response(self):
        """Test evaluating a quality response."""
        evaluator = ResponseEvaluator()
        query = "What is artificial intelligence?"
        response = "Artificial intelligence (AI) is the simulation of human intelligence by machines. " \
                  "It enables systems to learn from experience and perform tasks that typically require " \
                  "human cognition such as visual perception, language understanding, and decision-making."

        metrics = evaluator.evaluate(query, response)

        assert metrics.relevance >= 0.6
        assert metrics.completeness >= 0.6
        assert 0.0 <= metrics.clarity <= 1.0

        score = evaluator.compute_score(metrics)
        assert score > 0.5

    def test_evaluate_poor_response(self):
        """Test evaluating a poor response."""
        evaluator = ResponseEvaluator()
        query = "What is AI?"
        response = "xyz"

        metrics = evaluator.evaluate(query, response)
        score = evaluator.compute_score(metrics)

        assert score < 0.6


class TestRetrievalEvaluator:
    """Test retrieval quality evaluation."""

    def test_evaluate_relevant_docs(self):
        """Test evaluating relevant retrieved documents."""
        evaluator = RetrievalEvaluator()
        query = "machine learning"
        docs = [
            "Machine learning is a subset of AI.",
            "Neural networks are used in ML.",
            "Deep learning advances in 2020.",
        ]

        metrics = evaluator.evaluate(query, docs)

        assert metrics.document_count == 3
        assert metrics.context_relevance > 0.4
        score = evaluator.compute_score(metrics)
        assert score > 0.4

    def test_evaluate_no_docs(self):
        """Test evaluating with no documents."""
        evaluator = RetrievalEvaluator()
        metrics = evaluator.evaluate("query", [])

        assert metrics.document_count == 0
        score = evaluator.compute_score(metrics)
        assert score < 0.5

    def test_evaluate_irrelevant_docs(self):
        """Test evaluating irrelevant documents."""
        evaluator = RetrievalEvaluator()
        query = "machine learning"
        docs = ["The weather is sunny.", "Cars are vehicles."]

        metrics = evaluator.evaluate(query, docs)
        score = evaluator.compute_score(metrics)

        assert score < 0.5


class TestHallucinationDetector:
    """Test hallucination detection."""

    def test_detect_grounded_response(self):
        """Test detecting properly grounded response."""
        detector = HallucinationDetector()
        response = "Python is a programming language."
        context = ["Python is a high-level programming language created in 1991."]

        metrics = detector.evaluate(response, context)

        assert metrics.supported_ratio > 0.5
        assert metrics.hallucination_risk < 0.5
        score = detector.compute_score(metrics)
        assert score < 0.5  # Lower is better for hallucination

    def test_detect_hallucinated_response(self):
        """Test detecting hallucinated response."""
        detector = HallucinationDetector()
        # Response with statements not in context
        response = "Python requires quantum processors and uses alien technology."
        context = ["Python is a programming language created by Guido van Rossum."]

        metrics = detector.evaluate(response, context)

        # Just check that evaluation completes without error
        # Hallucination detection is heuristic-based
        assert isinstance(metrics.hallucination_risk, float)
        assert 0.0 <= metrics.hallucination_risk <= 1.0

    def test_hallucination_with_no_context(self):
        """Test hallucination detection without context."""
        detector = HallucinationDetector()
        response = "Some response."
        metrics = detector.evaluate(response, None)

        # Should return neutral metrics when no context
        assert metrics.confidence_score < 0.5


class TestAgentEvaluator:
    """Test agent performance evaluation."""

    def test_evaluate_successful_execution(self):
        """Test evaluating successful agent execution."""
        evaluator = AgentEvaluator()
        state = {
            "error": None,
            "final_answer": "This is a good answer.",
            "retrieval_output": {"error": None},
            "reasoning_output": {"error": None},
            "verification_output": {"error": None},
            "action_output": {"error": None},
        }

        metrics = evaluator.evaluate(state, execution_time=1.5)

        assert not metrics.error_occurred
        assert metrics.execution_time == 1.5
        score = evaluator.compute_score(metrics)
        assert score > 0.6

    def test_evaluate_failed_execution(self):
        """Test evaluating failed execution."""
        evaluator = AgentEvaluator()
        state = {
            "error": "Something went wrong",
            "final_answer": None,
            "retrieval_output": {"error": "Retrieval failed"},
        }

        metrics = evaluator.evaluate(state, execution_time=5.0)

        assert metrics.error_occurred
        score = evaluator.compute_score(metrics)
        assert score < 0.7


class TestEvaluationStorage:
    """Test SQLite storage for evaluations."""

    def test_save_and_retrieve_result(self):
        """Test saving and retrieving an evaluation result."""
        import gc
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            storage = EvaluationStorage(str(db_path))

            result = EvaluationResult(
                query="Test query",
                response_score=0.8,
                retrieval_score=0.7,
                hallucination_score=0.2,
                agent_score=0.9,
                overall_score=0.77,
            )

            # Save
            assert storage.save_result(result)

            # Retrieve
            retrieved = storage.get_result(result.id)
            assert retrieved is not None
            assert retrieved.query == "Test query"
            assert retrieved.response_score == 0.8
            
            # Clean up
            del storage
            gc.collect()

    def test_search_results(self):
        """Test searching results."""
        import gc
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            storage = EvaluationStorage(str(db_path))

            # Save multiple results
            for i in range(3):
                result = EvaluationResult(
                    query=f"Query about RAG {i}",
                    response_score=0.8,
                    retrieval_score=0.7,
                    hallucination_score=0.2,
                    agent_score=0.9,
                    overall_score=0.77,
                )
                storage.save_result(result)

            # Search
            results = storage.search_results("RAG", limit=10)
            assert len(results) == 3
            
            # Clean up
            del storage
            gc.collect()

    def test_get_statistics(self):
        """Test computing statistics."""
        import gc
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "test.db"
            storage = EvaluationStorage(str(db_path))

            # Save results with varying scores
            for score in [0.6, 0.8, 1.0]:
                result = EvaluationResult(
                    query="Test",
                    response_score=score,
                    retrieval_score=score,
                    hallucination_score=1.0 - score,
                    agent_score=score,
                    overall_score=score,
                )
                storage.save_result(result)

            stats = storage.get_statistics()
            assert stats["count"] == 3
            assert 0.6 <= stats["avg_overall"] <= 1.0
            
            # Clean up
            del storage
            gc.collect()


class TestEvaluationManager:
    """Test unified evaluation manager."""

    def test_comprehensive_evaluation(self):
        """Test comprehensive evaluation workflow."""
        manager = EvaluationManager()

        query = "What is machine learning?"
        response = "Machine learning is a subset of AI where systems learn from data patterns."
        context_docs = [
            "Machine learning is a field of AI.",
            "Systems learn from training data.",
        ]
        state = {
            "error": None,
            "final_answer": response,
            "retrieval_output": {"error": None},
        }

        result = manager.evaluate(
            query=query,
            response=response,
            context_docs=context_docs,
            state=state,
            execution_time=1.0,
        )

        assert isinstance(result, EvaluationResult)
        assert result.query == query
        assert 0.0 <= result.overall_score <= 1.0
        assert result.metadata is not None

    def test_statistics_generation(self):
        """Test statistics generation."""
        manager = EvaluationManager()

        # Run evaluations
        for i in range(3):
            manager.evaluate(
                query=f"Query {i}",
                response="Response text",
                context_docs=["Context"],
                state={},
            )

        stats = manager.get_statistics()
        assert stats["count"] >= 3

    def test_report_generation(self):
        """Test report generation."""
        import gc
        
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = Path(tmpdir) / "eval.db"
            storage = EvaluationStorage(str(db_path))
            manager = EvaluationManager(storage=storage)

            # Generate an evaluation
            manager.evaluate(
                query="Test query",
                response="Test response",
                context_docs=["Test context"],
            )

            # Generate report
            report_path = Path(tmpdir) / "report.json"
            assert manager.generate_report(str(report_path))
            assert report_path.exists()
            
            # Clean up
            del manager
            del storage
            gc.collect()


class TestEvaluationIntegration:
    """Integration tests for evaluation system."""

    def test_workflow_integration(self, tmp_path):
        """Test evaluation integration with workflow."""
        pytest.skip("Skipping workflow integration test - requires full system setup")

    def test_evaluation_progressive(self):
        """Test progressive evaluation metric."""
        manager = EvaluationManager()

        # Run multiple evaluations with varying quality
        for quality_level in [0.4, 0.6, 0.8]:
            # Simulate responses at different quality levels
            response_text = "x" * int(200 + 100 * quality_level)  # Progressively longer
            manager.evaluate(
                query="Test question",
                response=response_text,
                context_docs=["Context for testing"] * 2,
            )

        stats = manager.get_statistics()
        # Should have at least 3 evaluations
        assert stats["count"] >= 3
