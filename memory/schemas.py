"""Schemas for KnowledgeOS memory items and conversation messages."""

from datetime import datetime, timezone
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, Field


class MemoryItem(BaseModel):
    """Represents a persisted memory record.

    Fields:
    - id: Unique memory identifier.
    - content: Memory text content.
    - memory_type: Memory category (short_term or long_term).
    - timestamp: Creation/update timestamp in UTC.
    - metadata: Optional key/value metadata.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    content: str
    memory_type: Literal["short_term", "long_term"]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    metadata: dict[str, Any] = Field(default_factory=dict)


class ConversationMessage(BaseModel):
    """Represents one conversation message in short-term memory.

    Fields:
    - role: Message role (user, assistant, system).
    - content: Message content.
    - timestamp: Message timestamp in UTC.
    """

    role: Literal["user", "assistant", "system"]
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
