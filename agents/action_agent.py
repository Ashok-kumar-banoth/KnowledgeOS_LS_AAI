"""Action agent for tool selection and tool execution orchestration."""

from typing import TYPE_CHECKING, Any, Optional

from agents.base_agent import BaseAgent
from tools.database_tool import DatabaseTool
from tools.file_tool import FileTool
from tools.registry import ToolRegistry
from tools.search_tool import SearchTool
from utils.logger import logger

if TYPE_CHECKING:
    from memory.manager import MemoryManager


class ActionAgent(BaseAgent):
    """Agent that converts tool requests into external tool actions."""

    def __init__(
        self,
        registry: ToolRegistry | None = None,
        memory_manager: Optional["MemoryManager"] = None,
    ):
        super().__init__(name="action_agent", memory_manager=memory_manager)
        self.registry = registry or ToolRegistry()
        self._ensure_default_tools()

    def _ensure_default_tools(self) -> None:
        """Register default tools when not already present."""
        existing = {item["name"] for item in self.registry.list_tools()}
        defaults = [FileTool(), SearchTool(), DatabaseTool()]
        for tool in defaults:
            if tool.name not in existing:
                self.registry.register(tool)

    def select_tool(self, request: dict[str, Any]) -> str:
        """Select a tool based on explicit request or query intent heuristics."""
        explicit = request.get("tool_name") or request.get("tool")
        if explicit:
            return str(explicit)

        text = str(request.get("query", "")).lower()
        action = str(request.get("action", "")).lower()

        if action in {"read", "write", "report"} or any(
            token in text for token in ("file", "read", "write", "report")
        ):
            return "file_tool"

        if action in {"insert", "query"} or any(
            token in text for token in ("database", "store", "record", "sql")
        ):
            return "database_tool"

        return "search_tool"

    def execute_tool(self, tool_name: str, request: dict[str, Any]) -> dict[str, Any]:
        """Execute selected tool via registry."""
        logger.info(f"ActionAgent: executing tool {tool_name}")
        return self.registry.execute_tool(tool_name, request)

    def run(
        self,
        query: str | dict[str, Any],
        conversation_id: str = "default",
    ) -> dict[str, Any]:
        """Run tool-calling workflow for string or structured action request."""
        try:
            request: dict[str, Any]
            if isinstance(query, str):
                self.validate_input(query)
                request = {"action": "search", "query": query}
            elif isinstance(query, dict):
                request = query
            else:
                raise ValueError("Action request must be str or dict")

            recall_query = request.get("query", "") if isinstance(request, dict) else ""
            recalled = self._recall_memory_context(str(recall_query), conversation_id)
            if recalled["memory_context"]:
                request.setdefault("memory_context", recalled["memory_context"])

            tool_name = self.select_tool(request)
            result = self.execute_tool(tool_name, request)

            self._remember_interaction(
                conversation_id=conversation_id,
                user_content=str(request),
                assistant_content=str(result),
                persist_long_term=bool(result.get("success")),
                metadata={
                    "tool_name": tool_name,
                    "agent": self.name,
                },
            )

            return {
                "tool_name": tool_name,
                "tool_request": request,
                "tool_result": result,
                "success": result.get("success", False),
                "error": result.get("error"),
            }

        except Exception as exc:
            logger.error(f"ActionAgent failed: {exc}")
            return {
                "tool_name": None,
                "tool_request": query if isinstance(query, dict) else {"query": query},
                "tool_result": None,
                "success": False,
                "error": str(exc),
            }
