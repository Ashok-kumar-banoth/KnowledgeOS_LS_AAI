"""
Dependency injection and shared utilities for API endpoints.

Handles application state management, logging, and middleware setup.
"""

import time
from typing import Generator
from contextlib import contextmanager

from fastapi import Request, HTTPException
from utils.logger import logger
from evaluation import EvaluationManager


# Global application state
class AppState:
    """Manages application state and dependencies."""
    
    def __init__(self):
        self.knowledge_service = None
        self.evaluator = None
        self.request_count = 0
        self.total_execution_time = 0.0
    
    def initialize(self, knowledge_service):
        """Initialize application state with service."""
        self.knowledge_service = knowledge_service
        self.evaluator = EvaluationManager()
        logger.info("Application state initialized")
    
    def is_ready(self) -> bool:
        """Check if application is ready to handle requests."""
        return self.knowledge_service is not None


# Global app state instance
app_state = AppState()


def get_knowledge_service():
    """Get knowledge service from app state."""
    if app_state.knowledge_service is None:
        raise HTTPException(
            status_code=503,
            detail="Knowledge service not initialized"
        )
    return app_state.knowledge_service


def get_evaluator() -> EvaluationManager:
    """Get evaluation manager from app state."""
    if app_state.evaluator is None:
        raise HTTPException(
            status_code=503,
            detail="Evaluator not initialized"
        )
    return app_state.evaluator


async def request_logging_middleware(request: Request, call_next):
    """
    Middleware for logging requests and measuring execution time.
    
    Records request details and tracks metrics.
    """
    start_time = time.time()
    app_state.request_count += 1
    
    logger.info(f"Request {app_state.request_count}: {request.method} {request.url.path}")
    
    try:
        response = await call_next(request)
        execution_time = time.time() - start_time
        app_state.total_execution_time += execution_time
        
        logger.info(
            f"Request {app_state.request_count} completed in {execution_time:.3f}s "
            f"(status: {response.status_code})"
        )
        
        # Add custom headers
        response.headers["X-Process-Time"] = str(execution_time)
        response.headers["X-Request-ID"] = str(app_state.request_count)
        
        return response
    except Exception as e:
        execution_time = time.time() - start_time
        logger.error(f"Request {app_state.request_count} failed after {execution_time:.3f}s: {str(e)}")
        raise


@contextmanager
def execution_timer(operation_name: str):
    """Context manager to measure execution time."""
    start_time = time.time()
    logger.debug(f"Starting operation: {operation_name}")
    
    try:
        yield
    finally:
        execution_time = time.time() - start_time
        logger.debug(f"Operation '{operation_name}' completed in {execution_time:.3f}s")
