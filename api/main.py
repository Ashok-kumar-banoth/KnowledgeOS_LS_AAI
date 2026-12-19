"""
FastAPI main application for KnowledgeOS.

Sets up the REST API with all endpoints, middleware, and configuration.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.openapi.utils import get_openapi

from config.settings import settings
from utils.logger import logger
from api.routes import router
from api.dependencies import request_logging_middleware, app_state
from services.knowledge_service import KnowledgeService


# Lifespan context manager for startup and shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan management.
    
    Handles startup (initialize services) and shutdown (cleanup).
    """
    # Startup
    logger.info("Starting KnowledgeOS API...")
    try:
        knowledge_service = KnowledgeService()
        initialized = await knowledge_service.initialize()
        if initialized:
            app_state.initialize(knowledge_service)
            logger.info("KnowledgeOS API ready")
        else:
            logger.error("Failed to initialize KnowledgeService")
    except Exception as e:
        logger.error(f"Startup failed: {str(e)}", exc_info=True)
    
    yield
    
    # Shutdown
    logger.info("Shutting down KnowledgeOS API...")
    logger.info(f"Processed {app_state.request_count} requests")
    logger.info("KnowledgeOS API shutdown complete")


# Create FastAPI app
app = FastAPI(
    title="KnowledgeOS API",
    description="Production-ready multi-agent AI knowledge platform with RAG, evaluation, and memory",
    version="1.0.0",
    lifespan=lifespan,
)


# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure based on deployment environment
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Add custom middleware
@app.middleware("http")
async def logging_middleware(request: Request, call_next):
    """Request logging middleware."""
    return await request_logging_middleware(request, call_next)


# Exception handlers
@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Handle API validation errors."""
    logger.warning(f"Validation error: {exc}")
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Validation error",
            "error_type": "ValidationError",
            "timestamp": None,
        },
    )


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    """Handle HTTP exceptions."""
    logger.warning(f"HTTP error {exc.status_code}: {exc.detail}")
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "detail": exc.detail,
            "error_type": "HTTPException",
            "timestamp": None,
        },
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception):
    """Handle general exceptions."""
    logger.error(f"Unhandled exception: {str(exc)}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "error_type": "InternalServerError",
            "timestamp": None,
        },
    )


# Include routes at both root and /api/v1 for compatibility
app.include_router(router, tags=["knowledge"])
app.include_router(router, prefix="/api/v1", tags=["knowledge"])
from durable.api import router as durable_router
app.include_router(durable_router, prefix="/api/v1")


# Custom OpenAPI schema
def custom_openapi():
    """Customize OpenAPI schema."""
    if app.openapi_schema:
        return app.openapi_schema
    
    openapi_schema = get_openapi(
        title="KnowledgeOS API",
        version="1.0.0",
        description="Multi-agent AI knowledge system with evaluation and reliability",
        routes=app.routes,
    )
    
    openapi_schema["info"]["x-logo"] = {
        "url": "https://fastapi.tiangolo.com/img/logo-margin/logo-teal.png"
    }
    
    app.openapi_schema = openapi_schema
    return app.openapi_schema


app.openapi = custom_openapi


# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with API information."""
    return {
        "name": "KnowledgeOS API",
        "version": "1.0.0",
        "description": "Production-ready multi-agent AI knowledge platform",
        "docs": "/docs",
        "redoc": "/redoc",
        "openapi": "/openapi.json",
        "health": "/api/v1/health",
    }


# Startup event (for additional initialization if needed)
@app.on_event("startup")
async def startup_event():
    """Additional startup tasks."""
    logger.info("Application startup event triggered")


# Shutdown event (for cleanup if needed)
@app.on_event("shutdown")
async def shutdown_event():
    """Additional shutdown tasks."""
    logger.info("Application shutdown event triggered")


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        app,
        host=settings.api_host,
        port=settings.api_port,
        debug=settings.debug,
        log_level=settings.log_level.lower(),
    )
