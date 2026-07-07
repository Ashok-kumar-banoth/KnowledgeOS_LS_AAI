"""SQLite database tool for simple record storage and querying."""

import sqlite3
from pathlib import Path
from typing import Any

from tools.base_tool import BaseTool


class DatabaseTool(BaseTool):
    """Tool for persisting and querying key/value records with SQLite."""

    def __init__(self, db_path: str = "./data/processed/knowledgeos.db"):
        super().__init__(
            name="database_tool",
            description="Store and query records in SQLite",
        )
        self.db_path = db_path
        self._initialize_db()

    def _initialize_db(self) -> None:
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    key TEXT NOT NULL,
                    value TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()

    def validate(self, request: dict[str, Any]) -> bool:
        super().validate(request)

        action = request.get("action")
        if action not in {"insert", "query"}:
            raise ValueError(f"Unsupported database action: {action}")

        if action == "insert":
            if not request.get("key"):
                raise ValueError("Insert action requires 'key'")
            if "value" not in request:
                raise ValueError("Insert action requires 'value'")

        return True

    def execute(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            self.validate(request)
            action = request["action"]

            if action == "insert":
                with sqlite3.connect(self.db_path) as conn:
                    cursor = conn.execute(
                        "INSERT INTO records (key, value) VALUES (?, ?)",
                        (str(request["key"]), str(request["value"])),
                    )
                    conn.commit()
                    return self._success(action=action, row_id=cursor.lastrowid)

            key = request.get("key")
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                if key:
                    rows = conn.execute(
                        "SELECT id, key, value, created_at FROM records WHERE key = ? ORDER BY id DESC",
                        (str(key),),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT id, key, value, created_at FROM records ORDER BY id DESC"
                    ).fetchall()

            records = [dict(row) for row in rows]
            return self._success(action=action, records=records, count=len(records))

        except Exception as exc:
            return self._failure(str(exc), action=request.get("action"))
