"""Hallucination detection in LLM responses."""

from typing import Any

from evaluation.metrics import (
    compute_hallucination_risk,
    compute_supported_ratio,
    extract_unsupported_segments,
)
from evaluation.schemas import HallucinationMetrics
from utils.logger import logger


class HallucinationDetector:
    """Detect and quantify hallucination risk in generated responses."""

    def evaluate(
        self, response: str, context_docs: list[Any] | None = None
    ) -> HallucinationMetrics:
        """Evaluate hallucination risk by comparing response to context.

        Approach:
        - Extract sentences from response
        - Check each sentence for keyword overlap with context
        - Flag sentences with minimal support as potential hallucinations

        Args:
            response: Generated response to check.
            context_docs: Retrieved context documents.

        Returns:
            HallucinationMetrics with risk assessment.
        """
        logger.info("HallucinationDetector: evaluating hallucination risk")

        try:
            # Convert context docs to combined string
            context_text = self._combine_context(context_docs)

            if not context_text:
                logger.warning(
                    "HallucinationDetector: no context provided, cannot assess hallucination"
                )
                # Without context, we can't determine if response is hallucinated
                # Default to medium confidence
                return HallucinationMetrics(
                    supported_ratio=0.5,
                    hallucination_risk=0.5,
                    unsupported_segments=[],
                    confidence_score=0.3,
                )

            if not response:
                return HallucinationMetrics(
                    supported_ratio=0.0,
                    hallucination_risk=1.0,
                    unsupported_segments=["Response is empty"],
                    confidence_score=1.0,
                )

            # Compute hallucination metrics
            supported_ratio = compute_supported_ratio(response, context_text)
            hallucination_risk = compute_hallucination_risk(response, context_text)
            unsupported_segments = extract_unsupported_segments(response, context_text)

            # Confidence in assessment (higher when we have more context)
            context_length = len(context_text)
            confidence = min(1.0, 0.5 + context_length / 5000)  # Max 5000 chars for full confidence

            metrics = HallucinationMetrics(
                supported_ratio=supported_ratio,
                hallucination_risk=hallucination_risk,
                unsupported_segments=unsupported_segments[:5],  # Limit to 5 segments
                confidence_score=confidence,
            )

            logger.info(
                f"HallucinationDetector: assessment complete - "
                f"supported={supported_ratio:.2f}, risk={hallucination_risk:.2f}, "
                f"unsupported_count={len(unsupported_segments)}, confidence={confidence:.2f}"
            )

            return metrics

        except Exception as exc:
            logger.error(f"HallucinationDetector: evaluation failed: {exc}")
            return HallucinationMetrics(
                supported_ratio=0.5,
                hallucination_risk=0.5,
                unsupported_segments=[],
                confidence_score=0.2,
            )

    def compute_score(self, metrics: HallucinationMetrics) -> float:
        """Convert hallucination metrics to single score.

        Lower score = less hallucination (safer).
        - Pure hallucination_risk with confidence weighting
        - Confidence only applies if we have high trust in assessment

        Returns: Score 0.0-1.0 where lower is better.
        """
        # If confidence is low, return neutral score
        if metrics.confidence_score < 0.3:
            return 0.5

        # Otherwise, return risk score
        return metrics.hallucination_risk

    @staticmethod
    def _combine_context(docs: list[Any] | None) -> str:
        """Combine retrieved documents into single context string.

        Args:
            docs: List of documents in various formats.

        Returns:
            Combined context text.
        """
        if not docs:
            return ""

        result = []
        for doc in docs:
            if isinstance(doc, str):
                result.append(doc)
            elif isinstance(doc, dict):
                # Try common keys
                content = doc.get("content") or doc.get("text") or doc.get("page_content")
                if content:
                    result.append(str(content))
            elif hasattr(doc, "page_content"):
                # LangChain Document
                result.append(str(doc.page_content))
            elif hasattr(doc, "content"):
                result.append(str(doc.content))
            else:
                result.append(str(doc))

        return "\n\n".join(result)
