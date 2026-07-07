"""Unified memory manager coordinating short-term and long-term memory."""

from typing import Any

from memory.long_term import LongTermMemory
from memory.schemas import ConversationMessage, MemoryItem
from memory.short_term import ShortTermMemory
from memory.storage import MemoryStorage


class MemoryManager:
    """Unified interface for storing, recalling, and contextualizing memory."""

    def __init__(self, storage: MemoryStorage | None = None):
        self.storage = storage or MemoryStorage()
        self.short_term = ShortTermMemory(self.storage)
        self.long_term = LongTermMemory(self.storage)

    def remember(
        self,
        conversation_id: str,
        role: str,
        content: str,
        persist_long_term: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryItem | None:
        """Remember content in short-term and optionally long-term memory."""
        self.short_term.add_message(conversation_id, role, content)

        if persist_long_term:
            return self.long_term.store_memory(content=content, metadata=metadata)

        return None

    def recall(self, query: str, limit: int = 5) -> list[MemoryItem]:
        """Recall relevant long-term memories for a query."""
        return self.long_term.search_memory(query=query, limit=limit)

    def get_context(self, conversation_id: str, history_limit: int = 10) -> dict[str, Any]:
        """Get short-term context and formatted previous messages."""
        history = self.short_term.get_history(conversation_id, limit=history_limit)
        previous_messages = [
            {
                "role": msg.role,
                "content": msg.content,
                "timestamp": msg.timestamp.isoformat(),
            }
            for msg in history
        ]
        return {
            "conversation_id": conversation_id,
            "history": history,
            "previous_messages": previous_messages,
        }
