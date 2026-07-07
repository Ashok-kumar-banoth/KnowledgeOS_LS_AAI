"""Short-term memory implementation for conversation context."""

from memory.schemas import ConversationMessage
from memory.storage import MemoryStorage


class ShortTermMemory:
    """Stores and retrieves recent conversation history per session."""

    def __init__(self, storage: MemoryStorage):
        self.storage = storage

    def add_message(self, conversation_id: str, role: str, content: str) -> bool:
        """Add one message to session history."""
        message = ConversationMessage(role=role, content=content)
        return self.storage.save_message(conversation_id, message)

    def get_history(self, conversation_id: str, limit: int = 20) -> list[ConversationMessage]:
        """Get recent ordered conversation history for one session."""
        return self.storage.get_messages(conversation_id, limit=limit)

    def clear(self, conversation_id: str) -> int:
        """Clear all messages for one session."""
        return self.storage.clear_messages(conversation_id)
