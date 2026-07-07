"""Base tool abstraction for KnowledgeOS tool calling."""

from abc import ABC, abstractmethod
from typing import Any

from utils.logger import logger


class BaseTool(ABC):
    """Base class for all executable tools.

    Attributes:
        name: Unique tool identifier.
        description: Human-readable tool description.
    """

    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description

    def validate(self, request: dict[str, Any]) -> bool:
        """Validate a tool request payload before execution."""
        if not isinstance(request, dict):
            raise ValueError("Tool request must be a dictionary")

        if not request.get("action"):
            raise ValueError("Tool request must include an 'action' field")

        return True

    @abstractmethod
    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        """Execute tool action and return structured result."""
        raise NotImplementedError

    def _success(self, **kwargs: Any) -> dict[str, Any]:
        """Build a standard success payload."""
        payload = {"success": True, "tool": self.name}
        payload.update(kwargs)
        return payload

    def _failure(self, error: str, **kwargs: Any) -> dict[str, Any]:
        """Build a standard error payload."""
        logger.error(f"Tool {self.name} failed: {error}")
        payload = {"success": False, "tool": self.name, "error": error}
        payload.update(kwargs)
        return payload
