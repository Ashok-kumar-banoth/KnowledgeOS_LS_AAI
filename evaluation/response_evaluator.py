"""Response quality evaluation."""

from evaluation.metrics import (
    compute_clarity_score,
    compute_completeness_score,
    compute_grammar_score,
    compute_length_score,
    compute_relevance_score,
)
from evaluation.schemas import ResponseMetrics
from utils.logger import logger


class ResponseEvaluator:
    """Evaluate quality of generated responses."""

    def evaluate(self, query: str, response: str) -> ResponseMetrics:
        """Evaluate response quality across multiple dimensions.

        Dimensions:
        - Relevance: Does response address the query?
        - Completeness: Does response cover all aspects adequately?
        - Clarity: Is response easy to understand?
        - Length: Is response appropriately sized?
        - Grammar: Is response grammatically correct?

        Args:
            query: Original user query.
            response: Generated response to evaluate.

        Returns:
            ResponseMetrics with individual component scores.
        """
        logger.info("ResponseEvaluator: evaluating response quality")

        try:
            relevance = compute_relevance_score(query, response)
            completeness = compute_completeness_score(query, response)
            clarity = compute_clarity_score(response)
            length_score = compute_length_score(query, response)
            grammar_score = compute_grammar_score(response)

            metrics = ResponseMetrics(
                relevance=relevance,
                completeness=completeness,
                clarity=clarity,
                length_score=length_score,
                grammar_score=grammar_score,
            )

            logger.info(
                f"ResponseEvaluator: metrics computed - "
                f"relevance={relevance:.2f}, completeness={completeness:.2f}, "
                f"clarity={clarity:.2f}, length={length_score:.2f}, grammar={grammar_score:.2f}"
            )

            return metrics

        except Exception as exc:
            logger.error(f"ResponseEvaluator: evaluation failed: {exc}")
            # Return neutral scores on error
            return ResponseMetrics(
                relevance=0.5,
                completeness=0.5,
                clarity=0.5,
                length_score=0.5,
                grammar_score=0.5,
            )

    def compute_score(self, metrics: ResponseMetrics) -> float:
        """Combine individual metrics into single response quality score.

        Weights:
        - Relevance: 35%
        - Completeness: 30%
        - Clarity: 20%
        - Length: 10%
        - Grammar: 5%

        Returns: Score 0.0-1.0.
        """
        score = (
            0.35 * metrics.relevance
            + 0.30 * metrics.completeness
            + 0.20 * metrics.clarity
            + 0.10 * metrics.length_score
            + 0.05 * metrics.grammar_score
        )
        return min(1.0, max(0.0, score))
