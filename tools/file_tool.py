"""File tool for read/write/report actions."""

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from tools.base_tool import BaseTool


class FileTool(BaseTool):
    """Tool for file IO and report generation operations."""

    def __init__(self):
        super().__init__(
            name="file_tool",
            description="Read/write files and create text reports",
        )

    def validate(self, request: dict[str, Any]) -> bool:
        super().validate(request)

        action = request.get("action")
        if action not in {"read", "write", "report"}:
            raise ValueError(f"Unsupported file action: {action}")

        if action in {"read", "write"} and not request.get("path"):
            raise ValueError("File action requires 'path'")

        if action == "write" and "content" not in request:
            raise ValueError("Write action requires 'content'")

        return True

    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            self.validate(request)
            action = request["action"]

            if action == "read":
                path = Path(str(request["path"]))
                content = path.read_text(encoding="utf-8")
                return self._success(action=action, path=str(path), content=content)

            if action == "write":
                path = Path(str(request["path"]))
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(str(request["content"]), encoding="utf-8")
                return self._success(action=action, path=str(path), bytes_written=len(str(request["content"])))

            report_path = Path(str(request.get("path", "./data/processed/report.txt")))
            report_path.parent.mkdir(parents=True, exist_ok=True)
            title = str(request.get("title", "KnowledgeOS Report"))
            body = str(request.get("body", "No body provided"))
            content = (
                f"{title}\n"
                f"Generated: {datetime.now(timezone.utc).isoformat()}\n"
                f"{'=' * 40}\n"
                f"{body}\n"
            )
            report_path.write_text(content, encoding="utf-8")
            return self._success(action=action, path=str(report_path), content=content)

        except Exception as exc:
            return self._failure(str(exc), action=request.get("action"))
