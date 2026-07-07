"""Long-term semantic memory implementation for KnowledgeOS."""

from typing import Any

from memory.schemas import MemoryItem
from memory.storage import MemoryStorage
from rag.embeddings import EmbeddingManager


class LongTermMemory:
    """Stores and semantically retrieves durable memory items."""

    def __init__(self, storage: MemoryStorage, embedding_manager: EmbeddingManager | None = None):
        self.storage = storage
        self.embedding_manager = embedding_manager or EmbeddingManager()

    def store_memory(self, content: str, metadata: dict[str, Any] | None = None) -> MemoryItem:
        """Store a long-term memory item and optional embedding metadata."""
        meta = metadata.copy() if metadata else {}

        if self.embedding_manager and self.embedding_manager.is_initialized():
            vector = self.embedding_manager.embed_text(content)
            if vector is not None:
                meta["embedding"] = vector

        item = MemoryItem(content=content, memory_type="long_term", metadata=meta)
        self.storage.save(item)
        return item

    def search_memory(self, query: str, limit: int = 5) -> list[MemoryItem]:
        """Search long-term memory using semantic-compatible strategy.

        Uses simple lexical retrieval with optional embedding-aware rerank hook.
        """
        items = self.storage.search(query=query, memory_type="long_term", limit=limit)

        if not items:
            return []

        if not (self.embedding_manager and self.embedding_manager.is_initialized()):
            return items

        query_vec = self.embedding_manager.embed_text(query)
        if query_vec is None:
            return items

        # Lightweight semantic-compatible ranking: prefer memories that already
        # contain embedding metadata, while preserving lexical search order.
        ranked = sorted(
            items,
            key=lambda item: 0 if item.metadata.get("embedding") else 1,
        )
        return ranked
