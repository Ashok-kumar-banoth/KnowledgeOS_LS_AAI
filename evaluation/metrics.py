"""Metric computation utilities for evaluation framework."""

import re
from typing import Any

from utils.logger import logger


def compute_relevance_score(query: str, response: str) -> float:
    """Compute relevance of response to query using keyword overlap and length.

    Factors:
    - Keyword overlap: Does response contain query keywords?
    - Response length: Is response substantial enough?

    Returns: Score 0.0-1.0 where 1.0 is perfect relevance.
    """
    if not query or not response:
        return 0.0

    query_tokens = set(query.lower().split())
    response_tokens = set(response.lower().split())

    # Remove common stop words
    stop_words = {"the", "a", "an", "is", "are", "was", "were", "and", "or", "but"}
    query_tokens = query_tokens - stop_words
    response_tokens = response_tokens - stop_words

    if not query_tokens:
        return 0.5  # Neutral if query has no content words

    overlap = len(query_tokens & response_tokens)
    overlap_ratio = min(1.0, overlap / len(query_tokens))

    # Factor in response length (should be substantive)
    min_length = max(50, len(query) * 2)
    length_factor = min(1.0, len(response) / min_length)

    return 0.6 * overlap_ratio + 0.4 * length_factor


def compute_completeness_score(query: str, response: str) -> float:
    """Estimate completeness of response covering query aspects.

    Factors:
    - Response length relative to query complexity
    - Presence of explanation/details (detected by sentence count and structure)

    Returns: Score 0.0-1.0 where 1.0 is very complete.
    """
    if not response:
        return 0.0

    # Estimate query complexity (number of distinct concepts)
    query_complexity = len(query.split())

    # Response depth (sentences, paragraphs)
    sentences = len(re.split(r"[.!?]+", response.strip()))
    paragraphs = len(response.split("\n\n"))

    # Scoring: longer, more structured responses score higher
    base_score = min(1.0, sentences / (query_complexity / 3))
    structure_bonus = min(0.2, paragraphs * 0.05)

    return min(1.0, base_score + structure_bonus)


def compute_clarity_score(response: str) -> float:
    """Evaluate clarity of response using sentence structure heuristics.

    Factors:
    - Average sentence length (too long or too short reduces clarity)
    - Use of simple vs complex language (approximated by punctuation)
    - Presence of formatting indicators (bullets, lists)

    Returns: Score 0.0-1.0 where 1.0 is very clear.
    """
    if not response:
        return 0.0

    sentences = re.split(r"[.!?]+", response.strip())
    sentences = [s.strip() for s in sentences if s.strip()]

    if not sentences:
        return 0.3  # Penalize empty responses

    avg_sentence_length = sum(len(s.split()) for s in sentences) / len(sentences)

    # Ideal sentence length is 10-20 words
    length_score = 1.0 - abs(15 - avg_sentence_length) / 30
    length_score = max(0.3, min(1.0, length_score))

    # Check for formatting indicators (lists, bullet points)
    format_indicators = response.count("\n") + response.count("-") + response.count("•")
    structure_score = min(1.0, 0.5 + format_indicators * 0.05)

    return 0.7 * length_score + 0.3 * structure_score


def compute_length_score(query: str, response: str, ideal_length: int = 300) -> float:
    """Score appropriateness of response length.

    Too short = incomplete
    Too long = verbose/unfocused
    Ideal varies with query complexity.

    Returns: Score 0.0-1.0.
    """
    if not response:
        return 0.0

    response_len = len(response)
    query_complexity = len(query.split())

    # Scale ideal length with query complexity
    scaled_ideal = ideal_length * (query_complexity / 10)

    # Penalty for being too short or too long
    if response_len < 30:
        return 0.2

    ratio = response_len / scaled_ideal
    if 0.5 < ratio < 2.0:
        return 1.0
    elif 0.3 < ratio < 3.0:
        return 0.8
    else:
        return 0.5


def compute_grammar_score(response: str) -> float:
    """Estimate grammatical correctness using simple heuristics.

    Checks:
    - Balanced quotes and parentheses
    - Proper capitalization at sentence start
    - Common grammar patterns

    Returns: Score 0.0-1.0 where 1.0 is grammatically correct.
    """
    if not response:
        return 0.0

    score = 1.0

    # Check balanced quotes
    if response.count('"') % 2 != 0:
        score -= 0.1

    # Check balanced parentheses
    if response.count("(") != response.count(")"):
        score -= 0.1

    # Check capitalization (sentences should start with capital)
    sentences = re.split(r"[.!?]+", response.strip())
    improper_caps = 0
    for sent in sentences:
        sent = sent.strip()
        if sent and not sent[0].isupper() and sent[0].isalpha():
            improper_caps += 1

    if improper_caps > 0:
        score -= min(0.2, improper_caps * 0.1)

    # Check for common contractions (should be acceptable)
    score = max(0.3, score)
    return min(1.0, score)


def compute_context_relevance_score(query: str, context_docs: list[str]) -> float:
    """Evaluate relevance of retrieved context documents to query.

    Returns: Score 0.0-1.0 representing average relevance across documents.
    """
    if not context_docs:
        return 0.0

    scores = []
    query_tokens = set(query.lower().split()) - {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "and",
        "or",
        "but",
    }

    for doc in context_docs:
        if not doc:
            scores.append(0.0)
            continue

        doc_tokens = set(doc.lower().split())
        overlap = len(query_tokens & doc_tokens)

        if query_tokens:
            relevance = min(1.0, overlap / len(query_tokens))
        else:
            relevance = 0.5

        scores.append(relevance)

    return sum(scores) / len(scores) if scores else 0.0


def compute_document_usefulness_score(query: str, context_docs: list[str]) -> float:
    """Estimate usefulness of documents for answering query.

    Factors:
    - Document relevance to query
    - Document quality (length, structure)

    Returns: Score 0.0-1.0.
    """
    if not context_docs:
        return 0.0

    usefulness_scores = []

    for doc in context_docs:
        if not doc:
            usefulness_scores.append(0.0)
            continue

        # Relevance component
        relevance = compute_relevance_score(query, doc)

        # Quality component (longer docs with good structure)
        doc_len = len(doc)
        sentences = len(re.split(r"[.!?]+", doc.strip()))

        quality = min(1.0, doc_len / 200)  # Normalize by typical good doc length
        if sentences > 0:
            quality = 0.7 * quality + 0.3 * min(1.0, sentences / 5)

        # Combined score
        usefulness = 0.6 * relevance + 0.4 * quality
        usefulness_scores.append(usefulness)

    return sum(usefulness_scores) / len(usefulness_scores) if usefulness_scores else 0.0


def compute_supported_ratio(response: str, context: str) -> float:
    """Compute ratio of response supported by context.

    Approach:
    - Split response into sentences
    - Check each sentence for keyword overlap with context

    Returns: Score 0.0-1.0 representing fraction of response supported.
    """
    if not response or not context:
        return 0.0

    response_sentences = re.split(r"[.!?]+", response.strip())
    response_sentences = [s.strip() for s in response_sentences if s.strip()]

    if not response_sentences:
        return 0.0

    context_tokens = set(context.lower().split())
    supported_count = 0

    for sentence in response_sentences:
        sentence_tokens = set(sentence.lower().split())
        # Remove stop words
        sentence_tokens = sentence_tokens - {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "and",
            "or",
            "but",
            "this",
            "that",
            "it",
        }

        if sentence_tokens:
            overlap = len(sentence_tokens & context_tokens)
            if overlap > 0:
                supported_count += 1

    return supported_count / len(response_sentences)


def compute_hallucination_risk(response: str, context: str) -> float:
    """Estimate hallucination risk based on unsupported content.

    Returns: Score 0.0-1.0 where lower is better (less hallucination).
    """
    supported = compute_supported_ratio(response, context)
    # Risk is inverse of supported ratio
    return 1.0 - supported


def extract_unsupported_segments(response: str, context: str) -> list[str]:
    """Extract response segments not supported by context.

    Returns: List of unsupported sentence fragments.
    """
    if not response or not context:
        return []

    response_sentences = re.split(r"[.!?]+", response.strip())
    response_sentences = [s.strip() for s in response_sentences if s.strip()]

    context_tokens = set(context.lower().split())
    unsupported = []

    for sentence in response_sentences:
        sentence_tokens = set(sentence.lower().split())
        sentence_tokens = sentence_tokens - {
            "the",
            "a",
            "an",
            "is",
            "are",
            "was",
            "were",
            "and",
            "or",
            "but",
            "this",
            "that",
            "it",
        }

        if sentence_tokens:
            overlap = len(sentence_tokens & context_tokens)
            if overlap == 0:
                unsupported.append(sentence)

    return unsupported


def compute_overall_score(
    response_score: float,
    retrieval_score: float,
    hallucination_score: float,
    agent_score: float,
) -> float:
    """Compute weighted overall quality score.

    Weights reflect priorities:
    - Response quality: 40% (most important for users)
    - Retrieval quality: 25% (enables good responses)
    - Hallucination risk: 25% (safety critical)
    - Agent execution: 10% (infrastructure metric)

    Returns: Score 0.0-1.0.
    """
    # Invert hallucination score since lower is better
    hallucination_inverted = 1.0 - hallucination_score

    overall = (
        0.40 * response_score
        + 0.25 * retrieval_score
        + 0.25 * hallucination_inverted
        + 0.10 * agent_score
    )

    return min(1.0, max(0.0, overall))
