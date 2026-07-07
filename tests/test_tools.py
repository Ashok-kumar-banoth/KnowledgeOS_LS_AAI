"""Tests for Phase 7 tool framework and tool implementations."""

from pathlib import Path

from tools.base_tool import BaseTool
from tools.database_tool import DatabaseTool
from tools.file_tool import FileTool
from tools.registry import ToolRegistry
from tools.search_tool import SearchTool


class DummyTool(BaseTool):
    """Concrete tool for base abstraction tests."""

    def __init__(self):
        super().__init__(name="dummy_tool", description="Dummy test tool")

    def execute(self, request):
        self.validate(request)
        return self._success(action=request["action"], value=request.get("value"))


class TestBaseTool:
    """Test base tool behavior and validation."""

    def test_tool_creation(self):
        tool = DummyTool()
        assert tool.name == "dummy_tool"
        assert tool.description == "Dummy test tool"

    def test_tool_validation(self):
        tool = DummyTool()
        assert tool.validate({"action": "run"}) is True


class TestToolRegistry:
    """Test tool registration, lookup, and listing."""

    def test_registry_register_get_list(self):
        registry = ToolRegistry()
        tool = DummyTool()

        registry.register(tool)

        loaded = registry.get("dummy_tool")
        tools = registry.list_tools()

        assert loaded is tool
        assert len(tools) == 1
        assert tools[0]["name"] == "dummy_tool"


class TestFileTool:
    """Test file tool operations."""

    def test_file_read_write(self, tmp_path: Path):
        tool = FileTool()
        test_file = tmp_path / "sample.txt"

        write_result = tool.execute(
            {
                "action": "write",
                "path": str(test_file),
                "content": "hello knowledgeos",
            }
        )
        assert write_result["success"] is True

        read_result = tool.execute({"action": "read", "path": str(test_file)})
        assert read_result["success"] is True
        assert read_result["content"] == "hello knowledgeos"

    def test_file_report(self, tmp_path: Path):
        tool = FileTool()
        report_file = tmp_path / "report.txt"

        result = tool.execute(
            {
                "action": "report",
                "path": str(report_file),
                "title": "Daily Report",
                "body": "All systems operational",
            }
        )

        assert result["success"] is True
        assert report_file.exists()
        content = report_file.read_text(encoding="utf-8")
        assert "Daily Report" in content
        assert "All systems operational" in content


class TestSearchTool:
    """Test mocked search behavior."""

    def test_search_returns_results(self):
        tool = SearchTool()
        result = tool.execute({"action": "search", "query": "RAG"})

        assert result["success"] is True
        assert len(result["results"]) >= 1


class TestDatabaseTool:
    """Test SQLite-backed insert/query operations."""

    def test_database_insert_query(self, tmp_path: Path):
        db_path = tmp_path / "tool.db"
        tool = DatabaseTool(db_path=str(db_path))

        insert_result = tool.execute(
            {
                "action": "insert",
                "key": "project",
                "value": "KnowledgeOS",
            }
        )
        assert insert_result["success"] is True

        query_result = tool.execute({"action": "query", "key": "project"})
        assert query_result["success"] is True
        assert query_result["count"] >= 1
        assert query_result["records"][0]["key"] == "project"
