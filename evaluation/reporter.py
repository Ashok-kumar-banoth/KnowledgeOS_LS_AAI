"""Evaluation report generation."""

import json
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.schemas import EvaluationResult
from evaluation.storage import EvaluationStorage
from utils.logger import logger


class EvaluationReporter:
    """Generate evaluation reports from results."""

    def __init__(self, storage: EvaluationStorage | None = None):
        """Initialize reporter with optional storage backend.

        Args:
            storage: EvaluationStorage instance for querying results.
        """
        self.storage = storage or EvaluationStorage()

    def generate_report(
        self, output_path: str = "./data/evaluation_report.json"
    ) -> bool:
        """Generate comprehensive evaluation report.

        Report contains:
        - Summary statistics
        - Recent evaluations
        - Quality trends
        - Risk assessment

        Args:
            output_path: Path to write report JSON.

        Returns:
            True if successful, False otherwise.
        """
        logger.info("EvaluationReporter: generating comprehensive report")

        try:
            # Gather data
            stats = self.storage.get_statistics()
            recent_results = self.storage.get_results(limit=100)

            # Build report structure
            report = {
                "generated_at": datetime.now().isoformat(),
                "summary": self._build_summary(stats),
                "metrics": self._build_metrics(stats),
                "risk_assessment": self._build_risk_assessment(stats),
                "recent_evaluations": [
                    self._result_to_dict(r) for r in recent_results[:20]
                ],
                "trends": self._analyze_trends(recent_results),
                "recommendations": self._generate_recommendations(stats),
            }

            # Write report
            output_file = Path(output_path)
            output_file.parent.mkdir(parents=True, exist_ok=True)

            with open(output_file, "w") as f:
                json.dump(report, f, indent=2)

            logger.info(f"EvaluationReporter: report written to {output_path}")
            return True

        except Exception as exc:
            logger.error(f"EvaluationReporter: report generation failed: {exc}")
            return False

    def generate_query_report(
        self, query_pattern: str, output_path: str | None = None
    ) -> dict[str, Any]:
        """Generate report for specific query pattern.

        Args:
            query_pattern: Query text or pattern to match.
            output_path: Optional path to write report.

        Returns:
            Report dictionary.
        """
        logger.info(f"EvaluationReporter: generating query report for '{query_pattern}'")

        try:
            results = self.storage.search_results(query_pattern, limit=50)

            report = {
                "query_pattern": query_pattern,
                "generated_at": datetime.now().isoformat(),
                "result_count": len(results),
                "average_scores": self._compute_average_scores(results),
                "results": [self._result_to_dict(r) for r in results],
            }

            if output_path:
                output_file = Path(output_path)
                output_file.parent.mkdir(parents=True, exist_ok=True)
                with open(output_file, "w") as f:
                    json.dump(report, f, indent=2)
                logger.info(f"EvaluationReporter: query report written to {output_path}")

            return report

        except Exception as exc:
            logger.error(f"EvaluationReporter: query report generation failed: {exc}")
            return {}

    @staticmethod
    def _build_summary(stats: dict[str, Any]) -> dict[str, Any]:
        """Build summary section of report.

        Args:
            stats: Statistics dictionary from storage.

        Returns:
            Summary dictionary.
        """
        return {
            "total_evaluations": stats.get("count", 0),
            "average_overall_score": round(stats.get("avg_overall", 0.0), 3),
            "highest_score": round(stats.get("max_overall", 0.0), 3),
            "lowest_score": round(stats.get("min_overall", 0.0), 3),
            "score_range": round(
                stats.get("max_overall", 0.0) - stats.get("min_overall", 0.0), 3
            ),
        }

    @staticmethod
    def _build_metrics(stats: dict[str, Any]) -> dict[str, Any]:
        """Build detailed metrics section.

        Args:
            stats: Statistics dictionary.

        Returns:
            Metrics dictionary with component scores.
        """
        return {
            "response_quality": {
                "average": round(stats.get("avg_response", 0.0), 3),
                "weight": "40%",
                "interpretation": "Quality of generated responses",
            },
            "retrieval_quality": {
                "average": round(stats.get("avg_retrieval", 0.0), 3),
                "weight": "25%",
                "interpretation": "Quality of retrieved context",
            },
            "hallucination_risk": {
                "average": round(stats.get("avg_hallucination", 0.0), 3),
                "weight": "25%",
                "interpretation": "Risk of hallucinated content (lower is better)",
            },
            "agent_performance": {
                "average": round(stats.get("avg_agent", 0.0), 3),
                "weight": "10%",
                "interpretation": "Agent execution success",
            },
        }

    @staticmethod
    def _build_risk_assessment(stats: dict[str, Any]) -> dict[str, Any]:
        """Build risk assessment section.

        Args:
            stats: Statistics dictionary.

        Returns:
            Risk assessment dictionary.
        """
        avg_overall = stats.get("avg_overall", 0.0)
        avg_hallucination = stats.get("avg_hallucination", 0.0)

        if avg_overall >= 0.8:
            overall_status = "EXCELLENT"
            overall_risk = "LOW"
        elif avg_overall >= 0.6:
            overall_status = "GOOD"
            overall_risk = "MEDIUM"
        else:
            overall_status = "FAIR"
            overall_risk = "HIGH"

        if avg_hallucination <= 0.2:
            hallucination_status = "LOW"
        elif avg_hallucination <= 0.4:
            hallucination_status = "MODERATE"
        else:
            hallucination_status = "HIGH"

        return {
            "overall_status": overall_status,
            "overall_risk": overall_risk,
            "hallucination_status": hallucination_status,
            "recommendations_needed": avg_overall < 0.7,
        }

    @staticmethod
    def _analyze_trends(results: list[EvaluationResult]) -> dict[str, Any]:
        """Analyze trends in evaluation results.

        Args:
            results: List of evaluation results.

        Returns:
            Trends dictionary.
        """
        if not results:
            return {"trend": "insufficient_data"}

        # Calculate moving average for trend
        recent_scores = [r.overall_score for r in results[:10]]
        older_scores = [r.overall_score for r in results[10:20]]

        if not recent_scores or not older_scores:
            return {"trend": "insufficient_data"}

        recent_avg = sum(recent_scores) / len(recent_scores)
        older_avg = sum(older_scores) / len(older_scores)

        trend = "improving" if recent_avg > older_avg else "declining" if recent_avg < older_avg else "stable"

        return {
            "trend": trend,
            "recent_average": round(recent_avg, 3),
            "older_average": round(older_avg, 3),
            "change": round(recent_avg - older_avg, 3),
        }

    @staticmethod
    def _generate_recommendations(stats: dict[str, Any]) -> list[str]:
        """Generate recommendations based on statistics.

        Args:
            stats: Statistics dictionary.

        Returns:
            List of recommendation strings.
        """
        recommendations = []

        avg_response = stats.get("avg_response", 0.0)
        if avg_response < 0.6:
            recommendations.append(
                "Response quality is below target. Consider improving prompt engineering."
            )

        avg_retrieval = stats.get("avg_retrieval", 0.0)
        if avg_retrieval < 0.6:
            recommendations.append(
                "Retrieval quality needs improvement. Review retrieval strategy and vector store."
            )

        avg_hallucination = stats.get("avg_hallucination", 0.0)
        if avg_hallucination > 0.4:
            recommendations.append(
                "High hallucination risk detected. Strengthen grounding in retrieved context."
            )

        avg_agent = stats.get("avg_agent", 0.0)
        if avg_agent < 0.6:
            recommendations.append(
                "Agent execution success rate is low. Debug agent routing and error handling."
            )

        if not recommendations:
            recommendations.append("Performance metrics are within acceptable ranges.")

        return recommendations

    @staticmethod
    def _compute_average_scores(results: list[EvaluationResult]) -> dict[str, float]:
        """Compute average scores across results.

        Args:
            results: List of evaluation results.

        Returns:
            Dictionary with component averages.
        """
        if not results:
            return {}

        return {
            "response_score": round(
                sum(r.response_score for r in results) / len(results), 3
            ),
            "retrieval_score": round(
                sum(r.retrieval_score for r in results) / len(results), 3
            ),
            "hallucination_score": round(
                sum(r.hallucination_score for r in results) / len(results), 3
            ),
            "agent_score": round(
                sum(r.agent_score for r in results) / len(results), 3
            ),
            "overall_score": round(
                sum(r.overall_score for r in results) / len(results), 3
            ),
        }

    @staticmethod
    def _result_to_dict(result: EvaluationResult) -> dict[str, Any]:
        """Convert EvaluationResult to dictionary.

        Args:
            result: EvaluationResult instance.

        Returns:
            Dictionary representation.
        """
        return {
            "id": result.id,
            "query": result.query,
            "scores": {
                "response": round(result.response_score, 3),
                "retrieval": round(result.retrieval_score, 3),
                "hallucination": round(result.hallucination_score, 3),
                "agent": round(result.agent_score, 3),
                "overall": round(result.overall_score, 3),
            },
            "timestamp": result.timestamp.isoformat(),
            "metadata": result.metadata,
        }
