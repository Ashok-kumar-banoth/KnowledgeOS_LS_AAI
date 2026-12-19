"""
API routes for KnowledgeOS.

Defines all REST endpoints for the knowledge system.
"""

import re
from datetime import datetime
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException
from utils.logger import logger

from api.schemas import (
    QueryRequest,
    QueryResponse,
    SourceItem,
    HealthStatus,
    MetricsResponse,
    EvaluationMetrics,
    ErrorResponse,
)
from api.dependencies import (
    get_knowledge_service,
    get_evaluator,
    app_state,
    execution_timer,
)


router = APIRouter()


def _coerce_page_number(value: Any) -> Optional[int]:
    """Best-effort conversion of page metadata into an integer."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    try:
        page = int(str(value).strip())
    except (TypeError, ValueError):
        return None
    return page if page > 0 else None


def _short_snippet(text: Any, max_length: int = 200) -> str:
    """Create a compact snippet without returning the full document content."""
    if text is None:
        return ""
    text = re.sub(r"\s+", " ", str(text)).strip()
    if not text:
        return ""
    return text if len(text) <= max_length else text[: max_length - 3].rstrip() + "..."


def _format_source_item(source: Any) -> SourceItem:
    """Normalize a retrieved source into the public API shape."""
    if isinstance(source, SourceItem):
        return source

    if isinstance(source, dict):
        metadata = source.get("metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}

        title = (
            source.get("title")
            or metadata.get("source_file")
            or metadata.get("source")
            or metadata.get("title")
            or "Unknown"
        )
        page = _coerce_page_number(
            source.get("page")
            or metadata.get("page")
            or metadata.get("page_number")
            or metadata.get("page_num")
        )
        score = source.get("score")
        if score is None:
            score = source.get("similarity_score")
        if score is None:
            score = source.get("relevance")
        if score is None:
            score = metadata.get("score")
        if score is None:
            score = metadata.get("similarity_score")
        if score is None:
            score = metadata.get("relevance")

        snippet_text = source.get("snippet")
        if snippet_text is None:
            snippet_text = source.get("content") or source.get("page_content") or source.get("text") or ""

        return SourceItem(
            title=str(title),
            page=page,
            score=None if score is None else float(score),
            snippet=_short_snippet(snippet_text),
            content=_short_snippet(snippet_text),
            relevance=None if score is None else float(score),
        )

    if isinstance(source, tuple) and len(source) == 2:
        document, score = source
        return _format_source_item(
            {
                "title": None,
                "content": getattr(document, "page_content", ""),
                "score": score,
                "metadata": getattr(document, "metadata", {}) or {},
            }
        )

    if hasattr(source, "metadata") and hasattr(source, "page_content"):
        metadata = getattr(source, "metadata", {}) or {}
        if not isinstance(metadata, dict):
            metadata = {}
        title = metadata.get("source_file") or metadata.get("source") or metadata.get("title") or "Unknown"
        page = _coerce_page_number(
            metadata.get("page") or metadata.get("page_number") or metadata.get("page_num")
        )
        score = metadata.get("score") or metadata.get("similarity_score") or metadata.get("relevance")
        return SourceItem(
            title=str(title),
            page=page,
            score=None if score is None else float(score),
            snippet=_short_snippet(getattr(source, "page_content", "")),
            content=_short_snippet(getattr(source, "page_content", "")),
            relevance=None if score is None else float(score),
        )

    return SourceItem(
        title="Unknown",
        page=None,
        score=None,
        snippet=_short_snippet(str(source)),
        content=_short_snippet(str(source)),
        relevance=None,
    )


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={
        200: {
            "description": "Successful query response with formatted source metadata",
            "model": QueryResponse,
            "content": {
                "application/json": {
                    "example": {
                        "answer": "SQLite transactions guarantee atomicity.",
                        "sources": [
                            {
                                "title": "sqlite.txt",
                                "page": 1,
                                "score": 0.91,
                                "snippet": "SQLite transactions guarantee atomicity. Changes can be committed or rolled back.",
                            }
                        ],
                        "quality_score": 0.71,
                        "execution_time": 5.86,
                        "conversation_id": "conv_1783748000",
                        "metadata": {},
                    }
                }
            },
        },
        503: {"model": ErrorResponse},
        422: {"model": ErrorResponse},
        500: {"model": ErrorResponse},
    }
)
async def query_endpoint(
    request: QueryRequest,
    knowledge_service=Depends(get_knowledge_service),
):
    """
    Process a user query through the knowledge system.
    
    - Executes through LangGraph workflow
    - Retrieves relevant documents via RAG
    - Performs multi-agent reasoning
    - Evaluates response quality
    - Returns structured response with evaluation scores
    
    Args:
        request: Query request with query text and optional conversation_id
        knowledge_service: Injected knowledge service dependency
    
    Returns:
        QueryResponse: Response with answer, sources, and evaluation metrics
    
    Raises:
        HTTPException: On validation or processing errors
    """
    try:
        with execution_timer("query_processing"):
            # Validate request
            if not request.query or not request.query.strip():
                raise HTTPException(
                    status_code=422,
                    detail="Query cannot be empty"
                )
            
            logger.info(f"Processing query: {request.query[:100]}...")
            
            # Execute workflow through knowledge service
            result = await knowledge_service.process_query(
                query=request.query,
                conversation_id=request.conversation_id
            )
            
            # Extract components
            answer = result.get("answer", "")
            execution_time = result.get("execution_time", 0.0)
            quality_score = result.get("quality_score", 0.5)
            sources = result.get("sources", [])
            conversation_id = result.get("conversation_id", request.conversation_id or "default")
            
            # Build sources list with richer retrieval metadata
            source_items = []
            if request.include_sources and sources:
                for source in sources:
                    source_items.append(_format_source_item(source))
            
            # Build response
            response = QueryResponse(
                answer=answer,
                sources=source_items,
                quality_score=quality_score,
                execution_time=execution_time,
                conversation_id=conversation_id,
                metadata=result.get("metadata", {})
            )
            
            logger.info(
                f"Query completed: score={quality_score:.2f}, "
                f"time={execution_time:.2f}s, sources={len(source_items)}"
            )
            
            return response
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Query processing failed: {str(e)}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Query processing failed: {str(e)}"
        )


@router.get(
    "/health",
    response_model=HealthStatus,
)
async def health_endpoint():
    """
    Health check endpoint.
    
    Returns:
        HealthStatus: System health status and service information
    """
    try:
        with execution_timer("health_check"):
            is_ready = app_state.knowledge_service is not None
            evaluator_ready = app_state.evaluator is not None
            
            status = "healthy" if (is_ready and evaluator_ready) else "degraded"
            
            health_response = HealthStatus(
                status=status,
                version="1.0.0",
                services={
                    "knowledge_service": "ready" if is_ready else "not_ready",
                    "evaluator": "ready" if evaluator_ready else "not_ready",
                    "api": "ready",
                },
                timestamp=datetime.utcnow().isoformat()
            )
            
            logger.debug(f"Health check: {status}")
            return health_response
    
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Health check failed"
        )


@router.get(
    "/metrics",
    response_model=MetricsResponse,
)
async def metrics_endpoint(
    evaluator=Depends(get_evaluator),
):
    """
    Get evaluation metrics and statistics.
    
    Returns:
        MetricsResponse: Evaluation statistics and query metrics
    """
    try:
        with execution_timer("metrics_retrieval"):
            # Get evaluation statistics
            stats = evaluator.get_statistics()
            
            # Build evaluation metrics
            evaluation_metrics = EvaluationMetrics(
                total_evaluations=stats.get("count", 0),
                avg_quality_score=stats.get("avg_overall", 0.0),
                avg_response_score=stats.get("avg_response", 0.0),
                avg_retrieval_score=stats.get("avg_retrieval", 0.0),
                avg_hallucination_risk=stats.get("avg_hallucination", 0.0),
                avg_agent_score=stats.get("avg_agent", 0.0),
                min_quality=stats.get("min_overall", 0.0),
                max_quality=stats.get("max_overall", 1.0),
            )
            
            metrics_response = MetricsResponse(
                evaluation_metrics=evaluation_metrics,
                query_count=app_state.request_count,
                timestamp=datetime.utcnow().isoformat(),
            )
            
            logger.debug("Metrics retrieved successfully")
            return metrics_response
    
    except Exception as e:
        logger.error(f"Metrics retrieval failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Metrics retrieval failed"
        )


@router.get("/status")
async def status_endpoint():
    """
    Get application status summary.
    
    Returns:
        dict: Summary of application state
    """
    try:
        return {
            "status": "running",
            "version": "1.0.0",
            "requests_processed": app_state.request_count,
            "total_execution_time": f"{app_state.total_execution_time:.2f}s",
            "average_request_time": f"{app_state.total_execution_time / max(app_state.request_count, 1):.3f}s",
            "timestamp": datetime.utcnow().isoformat(),
        }
    except Exception as e:
        logger.error(f"Status check failed: {str(e)}")
        raise HTTPException(
            status_code=500,
            detail="Status check failed"
        )
