"""Retrieval quality evaluation."""

from typing import Any

from evaluation.metrics import (
    compute_context_relevance_score,
    compute_document_usefulness_score,
)
from evaluation.schemas import RetrievalMetrics
from utils.logger import logger


class RetrievalEvaluator:
    """Evaluate quality of retrieved context documents."""

    def evaluate(
        self, query: str, retrieved_docs: list[Any] | None = None
    ) -> RetrievalMetrics:
        """Evaluate retrieval quality.

        Factors:
        - Context relevance: Are retrieved docs relevant to query?
        - Document usefulness: Can docs help answer the query?
        - Document count: Retrieved appropriate number of docs?

        Args:
            query: Original user query.
            retrieved_docs: List of retrieved document strings or objects.

        Returns:
            RetrievalMetrics with component scores.
        """
        logger.info("RetrievalEvaluator: evaluating retrieval quality")

        try:
            # Convert docs to strings if needed
            doc_strings = self._extract_doc_strings(retrieved_docs)

            if not doc_strings:
                logger.warning("RetrievalEvaluator: no documents to evaluate")
                return RetrievalMetrics(
                    context_relevance=0.0,
                    document_usefulness=0.0,
                    document_count=0,
                    avg_relevance_score=0.0,
                )

            # Evaluate components
            context_relevance = compute_context_relevance_score(query, doc_strings)
            document_usefulness = compute_document_usefulness_score(query, doc_strings)

            # Document count scoring (optimal: 3-5 documents)
            doc_count = len(doc_strings)
            if 3 <= doc_count <= 5:
                doc_count_score = 1.0
            elif 1 <= doc_count <= 7:
                doc_count_score = 0.8
            elif doc_count > 7:
                doc_count_score = 0.6  # Too many documents
            else:
                doc_count_score = 0.4  # No documents

            metrics = RetrievalMetrics(
                context_relevance=context_relevance,
                document_usefulness=document_usefulness,
                document_count=doc_count,
                avg_relevance_score=context_relevance,
            )

            logger.info(
                f"RetrievalEvaluator: metrics computed - "
                f"context_relevance={context_relevance:.2f}, "
                f"usefulness={document_usefulness:.2f}, count={doc_count}"
            )

            return metrics

        except Exception as exc:
            logger.error(f"RetrievalEvaluator: evaluation failed: {exc}")
            return RetrievalMetrics(
                context_relevance=0.5,
                document_usefulness=0.5,
                document_count=len(retrieved_docs or []),
                avg_relevance_score=0.5,
            )

    def compute_score(self, metrics: RetrievalMetrics) -> float:
        """Combine individual metrics into single retrieval quality score.

        Weights:
        - Context relevance: 50%
        - Document usefulness: 40%
        - Document count appropriateness: 10%

        Returns: Score 0.0-1.0.
        """
        # Document count scoring
        doc_count_score = 1.0
        if metrics.document_count < 1:
            doc_count_score = 0.0
        elif metrics.document_count > 7:
            doc_count_score = 0.6
        elif metrics.document_count >= 3:
            doc_count_score = 1.0
        else:
            doc_count_score = 0.7

        score = (
            0.50 * metrics.context_relevance
            + 0.40 * metrics.document_usefulness
            + 0.10 * doc_count_score
        )

        return min(1.0, max(0.0, score))

    @staticmethod
    def _extract_doc_strings(docs: list[Any] | None) -> list[str]:
        """Extract string content from various document formats.

        Handles:
        - Plain strings
        - Dict objects with 'content' or 'text' key
        - Objects with 'page_content' attribute
        - LangChain Document objects

        Args:
            docs: List of documents in various formats.

        Returns:
            List of string contents.
        """
        if not docs:
            return []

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

        return result
