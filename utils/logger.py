"""
Logging configuration for KnowledgeOS.

Uses loguru for flexible, powerful logging with customizable formatting.
Provides a simple interface for logging throughout the application.
"""

import sys
from typing import Optional
from loguru import logger as _logger

# Remove default handler
_logger.remove()


def get_logger(name: Optional[str] = None) -> "logger":
    """
    Get a logger instance for the specified module.
    
    Args:
        name: Optional module name for better log identification.
              If not provided, defaults to the caller's module name.
    
    Returns:
        Configured logger instance from loguru.
    
    Example:
        >>> from utils.logger import get_logger
        >>> logger = get_logger(__name__)
        >>> logger.info("Application started")
    """
    # Configure logger with format
    _logger.add(
        sink=sys.stdout,
        format=(
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | "
            "{message}"
        ),
        level="DEBUG",
        colorize=True,
    )
    
    return _logger


# Default logger instance
logger = get_logger(__name__)
