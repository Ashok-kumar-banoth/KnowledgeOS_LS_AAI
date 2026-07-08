"""
API routes for KnowledgeOS.

Defines all REST endpoints for the knowledge system.
"""

from datetime import datetime
from typing import Optional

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


@router.post(
    "/query",
    response_model=QueryResponse,
    responses={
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
            
            # Build sources list with relevance
            source_items = []
            if request.include_sources and sources:
                for source in sources:
                    if isinstance(source, dict):
                        source_items.append(SourceItem(
                            title=source.get("title", "Unknown"),
                            content=source.get("content", source.get("page_content", ""))[:500],
                            relevance=source.get("relevance", 0.5)
                        ))
                    else:
                        source_items.append(SourceItem(
                            title="Source",
                            content=str(source)[:500],
                            relevance=0.5
                        ))
            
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
