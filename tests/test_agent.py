"""
Tests for AI agents module.

Tests BaseAgent and KnowledgeAgent functionality with mocking
to avoid external API calls and ensure test isolation.

All tests use mocks for LLM and retrieval components.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from langchain_core.documents import Document

from agents.base_agent import BaseAgent
from agents.knowledge_agent import KnowledgeAgent
from llm.schemas import AgentResponse
from config.settings import settings


class TestBaseAgentInitialization:
    """Test BaseAgent initialization and setup."""
    
    def test_base_agent_is_abstract(self) -> None:
        """Test that BaseAgent cannot be instantiated directly."""
        # BaseAgent is abstract, so we can't instantiate it
        assert BaseAgent.__abstractmethods__
    
    def test_base_agent_subclass_creation(self) -> None:
        """Test creating a concrete BaseAgent subclass."""
        class ConcreteAgent(BaseAgent):
            def run(self, query: str):
                return "test"
        
        agent = ConcreteAgent("test_agent")
        assert agent.name == "test_agent"
        assert not agent.initialized
    
    def test_agent_name_stored(self) -> None:
        """Test that agent name is stored."""
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("my_agent")
        assert agent.name == "my_agent"
    
    @patch("agents.base_agent.get_llm_client")
    def test_agent_initialization_success(self, mock_get_client) -> None:
        """Test successful agent initialization."""
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client
        
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("test")
        result = agent.initialize()
        
        assert result is True
        assert agent.initialized is True
        assert agent.llm_client is not None


class TestBaseAgentValidation:
    """Test BaseAgent input validation."""
    
    def test_validate_empty_input(self) -> None:
        """Test validation rejects empty input."""
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("test")
        with pytest.raises(ValueError):
            agent.validate_input("")
    
    def test_validate_whitespace_input(self) -> None:
        """Test validation rejects whitespace-only input."""
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("test")
        with pytest.raises(ValueError):
            agent.validate_input("   ")
    
    def test_validate_non_string_input(self) -> None:
        """Test validation rejects non-string input."""
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("test")
        with pytest.raises(ValueError):
            agent.validate_input(123)
    
    def test_validate_valid_input(self) -> None:
        """Test validation accepts valid input."""
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("test")
        result = agent.validate_input("valid input")
        assert result is True


class TestBaseAgentMethods:
    """Test BaseAgent methods."""
    
    @patch("agents.base_agent.get_llm_client")
    def test_is_initialized_false_before_init(self, mock_get_client) -> None:
        """Test is_initialized returns False before initialization."""
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("test")
        assert not agent.is_initialized()
    
    @patch("agents.base_agent.get_llm_client")
    def test_is_initialized_true_after_init(self, mock_get_client) -> None:
        """Test is_initialized returns True after initialization."""
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client
        
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("test")
        agent.initialize()
        assert agent.is_initialized()
    
    @patch("agents.base_agent.get_llm_client")
    def test_get_agent_info(self, mock_get_client) -> None:
        """Test getting agent information."""
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client
        
        class TestAgent(BaseAgent):
            def run(self, query):
                pass
        
        agent = TestAgent("info_test")
        agent.initialize()
        
        info = agent.get_info()
        assert info["name"] == "info_test"
        assert info["initialized"] is True
        assert "llm_ready" in info


class TestKnowledgeAgentInitialization:
    """Test KnowledgeAgent initialization."""
    
    def test_knowledge_agent_creation(self) -> None:
        """Test KnowledgeAgent creation."""
        agent = KnowledgeAgent()
        assert agent.name == "knowledge_agent"
        assert agent.retrieval_k == 4
    
    def test_knowledge_agent_with_custom_k(self) -> None:
        """Test KnowledgeAgent with custom retrieval_k."""
        agent = KnowledgeAgent(retrieval_k=8)
        assert agent.retrieval_k == 8
    
    @patch("agents.base_agent.get_llm_client")
    def test_knowledge_agent_initialize(self, mock_get_client) -> None:
        """Test KnowledgeAgent initialization."""
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client
        
        agent = KnowledgeAgent()
        result = agent.initialize()
        
        assert result is True
        assert agent.initialized is True


class TestKnowledgeAgentInputValidation:
    """Test KnowledgeAgent input validation."""
    
    def test_knowledge_agent_rejects_empty_query(self) -> None:
        """Test that agent rejects empty queries."""
        agent = KnowledgeAgent()
        with pytest.raises(ValueError):
            agent.run("")
    
    def test_knowledge_agent_rejects_whitespace_query(self) -> None:
        """Test that agent rejects whitespace-only queries."""
        agent = KnowledgeAgent()
        with pytest.raises(ValueError):
            agent.run("   ")


class TestKnowledgeAgentRetrieval:
    """Test KnowledgeAgent retrieval functionality."""
    
    @patch("agents.base_agent.get_llm_client")
    @patch("agents.knowledge_agent.KnowledgeRetriever")
    def test_retrieve_context(self, mock_retriever_class, mock_get_client) -> None:
        """Test context retrieval."""
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client
        
        # Mock retriever
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            Document(page_content="Content 1", metadata={"source_file": "doc1.pdf"}),
            Document(page_content="Content 2", metadata={"source_file": "doc2.pdf"}),
        ]
        mock_retriever_class.return_value = mock_retriever
        
        # Mock vector store
        mock_vector_store = MagicMock()
        mock_vector_store.is_initialized.return_value = True
        
        agent = KnowledgeAgent(vector_store=mock_vector_store)
        agent.initialize()
        
        docs = agent._retrieve_context("test query")
        assert len(docs) == 2
        assert docs[0].page_content == "Content 1"


class TestKnowledgeAgentFormatting:
    """Test KnowledgeAgent formatting methods."""
    
    def test_format_empty_context(self) -> None:
        """Test formatting empty document list."""
        agent = KnowledgeAgent()
        result = agent._format_context([])
        assert "[No context available]" in result
    
    def test_format_context_with_documents(self) -> None:
        """Test formatting documents into context."""
        agent = KnowledgeAgent()
        docs = [
            Document(page_content="Content A", metadata={"source_file": "file_a.pdf"}),
            Document(page_content="Content B", metadata={"source_file": "file_b.pdf"}),
        ]
        result = agent._format_context(docs)
        
        assert "Content A" in result
        assert "Content B" in result
        assert "file_a.pdf" in result
        assert "file_b.pdf" in result
    
    def test_create_prompt(self) -> None:
        """Test prompt creation."""
        agent = KnowledgeAgent()
        query = "What is AI?"
        context = "AI is artificial intelligence."
        
        prompt = agent._create_prompt(query, context)
        
        assert "What is AI?" in prompt
        assert "AI is artificial intelligence." in prompt
        assert "knowledge_agent" in prompt.lower() or "KNOWLEDGE" in prompt


class TestKnowledgeAgentResponse:
    """Test KnowledgeAgent response creation."""
    
    def test_create_response(self) -> None:
        """Test creating structured response."""
        agent = KnowledgeAgent()
        
        docs = [
            Document(page_content="Content", metadata={"source_file": "doc1.pdf"}),
        ]
        
        response = agent._create_response(
            answer="Test answer",
            documents=docs,
            query="Test query"
        )
        
        assert isinstance(response, AgentResponse)
        assert response.answer == "Test answer"
        assert "doc1.pdf" in response.sources
        assert response.confidence > 0
        assert "documents_retrieved" in response.metadata
    
    def test_create_response_confidence_scaling(self) -> None:
        """Test confidence scaling with document count."""
        agent = KnowledgeAgent()
        
        # Single document
        docs_1 = [Document(page_content="C1", metadata={"source_file": "doc1.pdf"})]
        response_1 = agent._create_response("Answer", docs_1, "Query")
        
        # Multiple documents
        docs_4 = [
            Document(page_content="C1", metadata={"source_file": f"doc{i}.pdf"})
            for i in range(4)
        ]
        response_4 = agent._create_response("Answer", docs_4, "Query")
        
        # More documents = higher confidence
        assert response_4.confidence > response_1.confidence


class TestKnowledgeAgentFullWorkflow:
    """Test complete KnowledgeAgent workflow."""
    
    @patch("agents.base_agent.get_llm_client")
    @patch("agents.knowledge_agent.KnowledgeRetriever")
    def test_full_agent_workflow(self, mock_retriever_class, mock_get_client) -> None:
        """Test complete agent workflow from query to response."""
        # Setup mocks
        mock_client = MagicMock()
        mock_response = MagicMock()
        mock_response.content = "Generated answer from LLM"
        mock_client.generate.return_value = mock_response
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client
        
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            Document(page_content="Relevant context", metadata={"source_file": "source.pdf"}),
        ]
        mock_retriever_class.return_value = mock_retriever
        
        mock_vector_store = MagicMock()
        mock_vector_store.is_initialized.return_value = True
        
        # Create and run agent
        agent = KnowledgeAgent(vector_store=mock_vector_store)
        agent.initialize()
        
        response = agent.run("What is machine learning?")
        
        # Verify response
        assert isinstance(response, AgentResponse)
        assert response.answer == "Generated answer from LLM"
        assert len(response.sources) > 0
        assert response.confidence > 0
    
    @patch("agents.base_agent.get_llm_client")
    def test_agent_workflow_no_vector_store(self, mock_get_client) -> None:
        """Test agent fails gracefully without vector store."""
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client
        
        agent = KnowledgeAgent(vector_store=None)
        agent.initialize()
        
        with pytest.raises(RuntimeError):
            agent.run("Test query")


class TestKnowledgeAgentConfiguration:
    """Test KnowledgeAgent configuration."""
    
    def test_agent_status(self) -> None:
        """Test getting agent status."""
        agent = KnowledgeAgent(retrieval_k=6)
        status = agent.get_status()
        
        assert "name" in status
        assert "initialized" in status
        assert "retriever_ready" in status
        assert status["retrieval_k"] == 6
    
    @patch("agents.knowledge_agent.KnowledgeRetriever")
    def test_set_vector_store(self, mock_retriever_class) -> None:
        """Test updating vector store."""
        mock_retriever = MagicMock()
        mock_retriever_class.return_value = mock_retriever
        
        agent = KnowledgeAgent()
        
        mock_store = MagicMock()
        agent.set_vector_store(mock_store)
        
        assert agent.vector_store is mock_store
        assert agent.retriever is not None


class TestAgentPrompts:
    """Test agent prompt integration."""
    
    def test_knowledge_agent_prompt_available(self) -> None:
        """Test that knowledge_agent prompt is available."""
        from llm.prompts import get_prompt, list_available_prompts
        
        available = list_available_prompts()
        assert "knowledge_agent" in available
        
        prompt = get_prompt("knowledge_agent")
        assert "knowledge" in prompt.lower()
        assert "context" in prompt.lower()


class TestAgentSchemas:
    """Test agent response schemas."""
    
    def test_agent_response_schema(self) -> None:
        """Test AgentResponse schema validation."""
        response = AgentResponse(
            answer="Test answer",
            sources=["doc1.pdf", "doc2.pdf"],
            confidence=0.85,
            metadata={"test": "value"}
        )
        
        assert response.answer == "Test answer"
        assert len(response.sources) == 2
        assert response.confidence == 0.85
    
    def test_agent_response_defaults(self) -> None:
        """Test AgentResponse default values."""
        response = AgentResponse(answer="Answer")
        
        assert response.sources == []
        assert response.confidence == 0.5
        assert response.metadata == {}
    
    def test_agent_response_validation(self) -> None:
        """Test AgentResponse field validation."""
        # Confidence must be numeric
        with pytest.raises(Exception):
            AgentResponse(answer="Answer", confidence="not a number")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
