"""SQLite storage backend for KnowledgeOS memory systems."""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

from memory.schemas import ConversationMessage, MemoryItem
from utils.logger import logger


class MemoryStorage:
    """Persist and query memory records with SQLite."""

    def __init__(self, db_path: str = "./data/processed/memory.db"):
        self.db_path = db_path
        self._initialize_db()

    def _initialize_db(self) -> None:
        """Create required tables if they do not exist."""
        path = Path(self.db_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id TEXT PRIMARY KEY,
                    content TEXT NOT NULL,
                    memory_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            conn.commit()
        logger.info("MemoryStorage initialized")

    def save(self, item: MemoryItem) -> bool:
        """Save or update a memory item."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO memory_items (id, content, memory_type, timestamp, metadata)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        item.id,
                        item.content,
                        item.memory_type,
                        item.timestamp.isoformat(),
                        json.dumps(item.metadata),
                    ),
                )
                conn.commit()
            logger.info(f"Saved memory item: {item.id}")
            return True
        except Exception as exc:
            logger.error(f"Failed to save memory item: {exc}")
            raise

    def get(self, memory_id: str) -> MemoryItem | None:
        """Get one memory item by id."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                row = conn.execute(
                    "SELECT id, content, memory_type, timestamp, metadata FROM memory_items WHERE id = ?",
                    (memory_id,),
                ).fetchone()

            if row is None:
                return None

            return MemoryItem(
                id=row["id"],
                content=row["content"],
                memory_type=row["memory_type"],
                timestamp=datetime.fromisoformat(row["timestamp"]),
                metadata=json.loads(row["metadata"] or "{}"),
            )
        except Exception as exc:
            logger.error(f"Failed to get memory item {memory_id}: {exc}")
            raise

    def search(
        self,
        query: str,
        memory_type: str | None = None,
        limit: int = 5,
    ) -> list[MemoryItem]:
        """Search memory items with SQL LIKE matching."""
        try:
            sql = """
                SELECT id, content, memory_type, timestamp, metadata
                FROM memory_items
                WHERE content LIKE ?
            """
            params: list[Any] = [f"%{query}%"]

            if memory_type:
                sql += " AND memory_type = ?"
                params.append(memory_type)

            sql += " ORDER BY timestamp DESC LIMIT ?"
            params.append(limit)

            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(sql, tuple(params)).fetchall()

            return [
                MemoryItem(
                    id=row["id"],
                    content=row["content"],
                    memory_type=row["memory_type"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                    metadata=json.loads(row["metadata"] or "{}"),
                )
                for row in rows
            ]
        except Exception as exc:
            logger.error(f"Failed to search memories: {exc}")
            raise

    def delete(self, memory_id: str) -> bool:
        """Delete a memory item by id."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute("DELETE FROM memory_items WHERE id = ?", (memory_id,))
                conn.commit()
            return cursor.rowcount > 0
        except Exception as exc:
            logger.error(f"Failed to delete memory item {memory_id}: {exc}")
            raise

    def save_message(self, conversation_id: str, message: ConversationMessage) -> bool:
        """Save one conversation message in short-term memory."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO conversation_messages (conversation_id, role, content, timestamp)
                    VALUES (?, ?, ?, ?)
                    """,
                    (
                        conversation_id,
                        message.role,
                        message.content,
                        message.timestamp.isoformat(),
                    ),
                )
                conn.commit()
            return True
        except Exception as exc:
            logger.error(f"Failed to save conversation message: {exc}")
            raise

    def get_messages(self, conversation_id: str, limit: int = 20) -> list[ConversationMessage]:
        """Retrieve recent messages for a conversation id."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT role, content, timestamp
                    FROM conversation_messages
                    WHERE conversation_id = ?
                    ORDER BY id DESC
                    LIMIT ?
                    """,
                    (conversation_id, limit),
                ).fetchall()

            messages = [
                ConversationMessage(
                    role=row["role"],
                    content=row["content"],
                    timestamp=datetime.fromisoformat(row["timestamp"]),
                )
                for row in rows
            ]
            messages.reverse()
            return messages
        except Exception as exc:
            logger.error(f"Failed to retrieve conversation history: {exc}")
            raise

    def clear_messages(self, conversation_id: str) -> int:
        """Clear all messages for one conversation id."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "DELETE FROM conversation_messages WHERE conversation_id = ?",
                    (conversation_id,),
                )
                conn.commit()
            return cursor.rowcount
        except Exception as exc:
            logger.error(f"Failed to clear conversation messages: {exc}")
            raise
