import asyncio
from pathlib import Path
from unittest.mock import Mock, patch

from services.knowledge_service import KnowledgeService


class DummyAgent:
    def __init__(self, *args, **kwargs):
        self.initialized = False

    def set_memory_manager(self, memory_manager):
        self.memory_manager = memory_manager

    def initialize(self):
        self.initialized = True


def test_initialize_loads_existing_vector_store(tmp_path: Path):
    service = KnowledgeService()
    fake_vector_store = Mock()
    fake_vector_store.db_path = tmp_path / "vectorstore"
    fake_vector_store.db_path.mkdir(parents=True, exist_ok=True)
    (fake_vector_store.db_path / "index.faiss").touch()
    (fake_vector_store.db_path / "index.pkl").touch()
    fake_vector_store.load.return_value = True
    fake_vector_store.is_initialized.return_value = True

    with patch("services.knowledge_service.VectorStoreManager", return_value=fake_vector_store), \
         patch("services.knowledge_service.MemoryManager", return_value=Mock()), \
         patch("services.knowledge_service.SupervisorAgent", DummyAgent), \
         patch("services.knowledge_service.RetrievalAgent", DummyAgent), \
         patch("services.knowledge_service.ReasoningAgent", DummyAgent), \
         patch("services.knowledge_service.VerificationAgent", DummyAgent), \
         patch("services.knowledge_service.ActionAgent", DummyAgent), \
         patch("services.knowledge_service.KnowledgeAgent", DummyAgent), \
         patch("services.knowledge_service.KnowledgeGraph") as mock_graph:
        mock_graph.return_value.build.return_value = None

        result = asyncio.run(service.initialize())

    assert result is True
    fake_vector_store.load.assert_called_once()
