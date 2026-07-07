"""Tool registry for dynamic tool discovery and execution."""

from typing import Any

from tools.base_tool import BaseTool


class ToolRegistry:
    """Registry that manages available tools for action execution."""

    def __init__(self):
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """Register a tool instance by its unique name."""
        if tool.name in self._tools:
            raise ValueError(f"Tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        """Get a registered tool by name."""
        if name not in self._tools:
            raise KeyError(f"Tool not found: {name}")
        return self._tools[name]

    def list_tools(self) -> list[dict[str, str]]:
        """List tool metadata for prompt/tool selection layers."""
        return [
            {"name": tool.name, "description": tool.description}
            for tool in self._tools.values()
        ]

    def execute_tool(self, name: str, request: dict[str, Any]) -> dict[str, Any]:
        """Execute a named tool with request payload."""
        tool = self.get(name)
        return tool.execute(request)
