"""Search tool with mocked implementation for MCP-ready architecture."""

from typing import Any

from tools.base_tool import BaseTool


class SearchTool(BaseTool):
    """Mocked search interface for future external API integration."""

    def __init__(self):
        super().__init__(
            name="search_tool",
            description="Search external knowledge sources (mocked)",
        )

    def validate(self, request: dict[str, Any]) -> bool:
        super().validate(request)

        if request.get("action") != "search":
            raise ValueError("SearchTool supports only 'search' action")

        query = request.get("query")
        if not query or not str(query).strip():
            raise ValueError("Search action requires a non-empty 'query'")

        return True

    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            self.validate(request)
            query = str(request["query"]).lower()

            mocked_index = [
                {"title": "RAG Basics", "url": "mock://rag/basics", "snippet": "RAG combines retrieval and generation."},
                {"title": "LangGraph Routing", "url": "mock://graph/routing", "snippet": "LangGraph supports conditional edges and stateful nodes."},
                {"title": "Tool Calling", "url": "mock://tools/calling", "snippet": "Agents can invoke tools for external actions."},
            ]

            results = [
                doc for doc in mocked_index
                if query in doc["title"].lower() or query in doc["snippet"].lower()
            ]

            if not results:
                results = mocked_index[:1]

            return self._success(action="search", query=request["query"], results=results)

        except Exception as exc:
            return self._failure(str(exc), action=request.get("action"))
