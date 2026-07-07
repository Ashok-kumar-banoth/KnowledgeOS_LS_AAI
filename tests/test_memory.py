"""Tests for Phase 8 memory system."""

from pathlib import Path

from memory.long_term import LongTermMemory
from memory.manager import MemoryManager
from memory.schemas import ConversationMessage, MemoryItem
from memory.short_term import ShortTermMemory
from memory.storage import MemoryStorage


class FakeEmbeddingManager:
    """Fake embedding manager for deterministic unit tests."""

    def is_initialized(self) -> bool:
        return True

    def embed_text(self, text: str) -> list[float]:
        return [float(len(text)), 1.0, 0.5]


class TestMemorySchemas:
    """Validate memory schema creation and field types."""

    def test_memory_item_schema(self):
        item = MemoryItem(content="Important fact", memory_type="long_term")
        assert item.id
        assert item.content == "Important fact"
        assert item.memory_type == "long_term"

    def test_conversation_message_schema(self):
        msg = ConversationMessage(role="user", content="Hello")
        assert msg.role == "user"
        assert msg.content == "Hello"


class TestMemoryStorage:
    """Validate SQLite storage save/get/search/delete operations."""

    def test_save_get_search_delete(self, tmp_path: Path):
        storage = MemoryStorage(db_path=str(tmp_path / "memory.db"))
        item = MemoryItem(content="RAG helps grounding", memory_type="long_term")

        assert storage.save(item) is True

        loaded = storage.get(item.id)
        assert loaded is not None
        assert loaded.content == "RAG helps grounding"

        found = storage.search("grounding", memory_type="long_term", limit=5)
        assert len(found) >= 1

        deleted = storage.delete(item.id)
        assert deleted is True
        assert storage.get(item.id) is None


class TestShortTermMemory:
    """Validate conversation message management."""

    def test_add_get_clear_history(self, tmp_path: Path):
        storage = MemoryStorage(db_path=str(tmp_path / "short_term.db"))
        short_term = ShortTermMemory(storage)

        conversation_id = "conv-1"
        short_term.add_message(conversation_id, "user", "Hi")
        short_term.add_message(conversation_id, "assistant", "Hello")

        history = short_term.get_history(conversation_id, limit=10)
        assert len(history) == 2
        assert history[0].role == "user"
        assert history[1].role == "assistant"

        removed = short_term.clear(conversation_id)
        assert removed == 2
        assert short_term.get_history(conversation_id) == []


class TestLongTermMemory:
    """Validate durable memory storage and retrieval."""

    def test_store_and_search_memory(self, tmp_path: Path):
        storage = MemoryStorage(db_path=str(tmp_path / "long_term.db"))
        long_term = LongTermMemory(storage, embedding_manager=FakeEmbeddingManager())

        stored = long_term.store_memory(
            "KnowledgeOS uses multi-agent workflows",
            metadata={"topic": "architecture"},
        )
        assert stored.id

        results = long_term.search_memory("multi-agent", limit=5)
        assert len(results) >= 1
        assert results[0].memory_type == "long_term"


class TestMemoryManager:
    """Validate unified memory manager interface."""

    def test_remember_recall_context(self, tmp_path: Path):
        storage = MemoryStorage(db_path=str(tmp_path / "manager.db"))
        manager = MemoryManager(storage=storage)

        conversation_id = "session-123"
        manager.remember(
            conversation_id=conversation_id,
            role="user",
            content="Explain RAG",
            persist_long_term=False,
        )
        manager.remember(
            conversation_id=conversation_id,
            role="assistant",
            content="RAG combines retrieval with generation.",
            persist_long_term=True,
            metadata={"quality": "high"},
        )

        recalled = manager.recall("retrieval", limit=5)
        assert len(recalled) >= 1

        context = manager.get_context(conversation_id)
        assert context["conversation_id"] == conversation_id
        assert len(context["history"]) == 2
        assert len(context["previous_messages"]) == 2
