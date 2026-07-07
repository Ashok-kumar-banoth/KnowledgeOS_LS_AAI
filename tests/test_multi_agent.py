"""Tests for Phase 6 multi-agent system."""

from unittest.mock import MagicMock, patch

from langchain_core.documents import Document

from agents.reasoning_agent import ReasoningAgent
from agents.retrieval_agent import RetrievalAgent
from agents.supervisor_agent import SupervisorAgent
from agents.verification_agent import VerificationAgent
from graph.nodes import aggregator_node
from graph.state import AgentState
from graph.workflow import KnowledgeGraph


def make_state(query: str = "How does RAG work?") -> AgentState:
    """Create a default state payload for multi-agent tests."""
    return {
        "user_query": query,
        "context": [],
        "agent_response": None,
        "next_action": "input_node",
        "error": None,
        "retrieved_documents": [],
        "retrieval_output": None,
        "reasoning_output": None,
        "verification_output": None,
        "final_answer": "",
        "supervisor_decision": None,
    }


class TestSupervisorAgent:
    """Test supervisor decisions and routing logic."""

    @patch("agents.base_agent.get_llm_client")
    def test_supervisor_decision(self, mock_get_client) -> None:
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_client.generate_using_template.return_value = MagicMock(
            success=True,
            content="needs retrieval and reasoning",
        )
        mock_get_client.return_value = mock_client

        agent = SupervisorAgent()
        agent.initialize()

        result = agent.run("What are the benefits of RAG?")

        assert "analysis" in result
        assert "selected_agents" in result
        assert "retrieval_agent_node" in result["selected_agents"]
        assert "verification_agent_node" in result["selected_agents"]


class TestRetrievalAgent:
    """Test retrieval agent over existing RAG retriever."""

    @patch("agents.base_agent.get_llm_client")
    @patch("agents.retrieval_agent.KnowledgeRetriever")
    def test_retrieval_agent(self, mock_retriever_cls, mock_get_client) -> None:
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_get_client.return_value = mock_client

        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            Document(page_content="chunk one", metadata={"source_file": "doc1.pdf"}),
            Document(page_content="chunk two", metadata={"source_file": "doc2.pdf"}),
        ]
        mock_retriever.format_retrieved_context.return_value = "context text"
        mock_retriever_cls.return_value = mock_retriever

        vector_store = MagicMock()
        agent = RetrievalAgent(vector_store=vector_store, retrieval_k=2)
        agent.initialize()

        result = agent.run("What is RAG?")

        assert result["count"] == 2
        assert result["sources"] == ["doc1.pdf", "doc2.pdf"]
        assert result["context"] == "context text"


class TestReasoningAgent:
    """Test reasoning generation over retrieved context."""

    @patch("agents.base_agent.get_llm_client")
    def test_reasoning_agent(self, mock_get_client) -> None:
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_client.generate_using_template.return_value = MagicMock(
            success=True,
            content="Reasoned answer based on context",
        )
        mock_get_client.return_value = mock_client

        agent = ReasoningAgent()
        agent.initialize()

        result = agent.run_with_context(
            query="Explain RAG",
            context="RAG retrieves and augments context",
        )

        assert "analysis" in result
        assert result["used_context"] is True


class TestVerificationAgent:
    """Test verification and confidence scoring."""

    @patch("agents.base_agent.get_llm_client")
    def test_verification_agent(self, mock_get_client) -> None:
        mock_client = MagicMock()
        mock_client.is_initialized.return_value = True
        mock_client.generate_using_template.return_value = MagicMock(
            success=True,
            content="High confidence: evidence supports the answer.",
        )
        mock_get_client.return_value = mock_client

        agent = VerificationAgent()
        agent.initialize()

        result = agent.run_verification(
            query="Explain RAG",
            reasoning_output="RAG combines retrieval and generation",
            sources=["doc1.pdf"],
        )

        assert "verification" in result
        assert result["confidence"] >= 0.9
        assert result["source_count"] == 1


class TestAggregator:
    """Test aggregation of parallel outputs."""

    def test_aggregation(self) -> None:
        state = make_state("Explain RAG")
        state["retrieval_output"] = {
            "sources": ["doc1.pdf"],
            "context": "retrieved context",
            "count": 1,
        }
        state["reasoning_output"] = {
            "analysis": "RAG retrieves evidence then generates answers.",
            "used_context": True,
        }
        state["verification_output"] = {
            "verification": "Looks grounded",
            "confidence": 0.88,
            "source_count": 1,
        }

        updated = aggregator_node(state)

        assert updated["final_answer"]
        assert updated["agent_response"] is not None
        assert updated["agent_response"].confidence == 0.88
        assert updated["agent_response"].sources == ["doc1.pdf"]


class TestMultiAgentWorkflow:
    """Test complete supervisor + parallel + aggregator execution."""

    def test_complete_workflow(self) -> None:
        supervisor = MagicMock()
        supervisor.run.return_value = {
            "analysis": {
                "requires_retrieval": True,
                "requires_reasoning": True,
                "requires_verification": True,
            },
            "selected_agents": [
                "retrieval_agent_node",
                "reasoning_agent_node",
                "verification_agent_node",
            ],
        }

        retrieval = MagicMock()
        retrieval.run.return_value = {
            "documents": [
                Document(page_content="ctx", metadata={"source_file": "doc1.pdf"})
            ],
            "sources": ["doc1.pdf"],
            "context": "ctx",
            "count": 1,
        }

        reasoning = MagicMock()
        reasoning.run_with_context.return_value = {
            "analysis": "Final reasoning",
            "used_context": True,
        }

        verification = MagicMock()
        verification.run_verification.return_value = {
            "verification": "Verified",
            "confidence": 0.92,
            "source_count": 1,
        }

        graph = KnowledgeGraph(
            supervisor_agent=supervisor,
            retrieval_agent=retrieval,
            reasoning_agent=reasoning,
            verification_agent=verification,
        )

        result = graph.run("How does RAG improve answer quality?")

        assert result["error"] is None
        assert result["agent_response"] is not None
        assert result["agent_response"].answer == "Final reasoning"
        assert result["agent_response"].confidence == 0.92
        assert "action_output" in result
        assert result["next_action"] == "end"
