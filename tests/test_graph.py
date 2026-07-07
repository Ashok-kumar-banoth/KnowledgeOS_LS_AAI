"""Tests for the Phase 5 LangGraph workflow engine."""

from unittest.mock import Mock

from graph.edges import should_retrieve
from graph.nodes import input_node, knowledge_agent_node, response_node
from graph.state import AgentState
from graph.workflow import KnowledgeGraph
from llm.schemas import AgentResponse


def make_state(query: str = "What is RAG?") -> AgentState:
    """Create a default state payload for tests."""
    return {
        "user_query": query,
        "context": [],
        "agent_response": None,
        "next_action": "input_node",
        "error": None,
    }


class TestAgentState:
    """Validate state creation and required fields."""

    def test_state_creation(self):
        state = make_state()

        assert state["user_query"] == "What is RAG?"
        assert state["context"] == []
        assert state["agent_response"] is None
        assert state["next_action"] == "input_node"
        assert state["error"] is None


class TestGraphNodes:
    """Validate individual node behavior."""

    def test_input_node_success(self):
        state = make_state("  How does retrieval work?  ")

        updated = input_node(state)

        assert updated["user_query"] == "How does retrieval work?"
        assert updated["next_action"] == "knowledge_agent_node"
        assert updated["error"] is None

    def test_input_node_invalid_query(self):
        state = make_state("   ")

        updated = input_node(state)

        assert updated["error"] is not None
        assert updated["next_action"] == "response_node"

    def test_knowledge_agent_node_success(self):
        state = make_state("What is LangGraph?")

        fake_response = AgentResponse(
            answer="LangGraph orchestrates stateful workflows.",
            sources=["docs/langgraph.md"],
            confidence=0.9,
            metadata={"documents_retrieved": 2},
        )

        mock_agent = Mock()
        mock_agent.run.return_value = fake_response

        updated = knowledge_agent_node(state, knowledge_agent=mock_agent)

        assert updated["agent_response"] == fake_response
        assert updated["next_action"] == "response_node"
        assert updated["error"] is None
        mock_agent.run.assert_called_once_with("What is LangGraph?")

    def test_knowledge_agent_node_error(self):
        state = make_state("What is LangGraph?")

        mock_agent = Mock()
        mock_agent.run.side_effect = RuntimeError("Agent failed")

        updated = knowledge_agent_node(state, knowledge_agent=mock_agent)

        assert updated["agent_response"] is None
        assert "Agent failed" in (updated["error"] or "")
        assert updated["next_action"] == "response_node"

    def test_response_node(self):
        state = make_state()

        updated = response_node(state)

        assert updated["next_action"] == "end"


class TestGraphEdges:
    """Validate routing logic for conditional edges."""

    def test_should_retrieve_default(self):
        state = make_state("Explain embeddings")

        route = should_retrieve(state)

        assert route == "knowledge_agent_node"

    def test_should_retrieve_on_error(self):
        state = make_state("Explain embeddings")
        state["error"] = "validation error"

        route = should_retrieve(state)

        assert route == "response_node"


class TestKnowledgeGraphWorkflow:
    """Validate graph compilation and execution."""

    def test_workflow_compilation(self):
        graph = KnowledgeGraph(knowledge_agent=Mock())

        app = graph.build()

        assert app is not None
        assert graph.app is app

    def test_complete_graph_execution(self):
        fake_response = AgentResponse(
            answer="RAG retrieves relevant context before generation.",
            sources=["rag-guide.pdf"],
            confidence=0.95,
            metadata={"documents_retrieved": 3},
        )

        mock_agent = Mock()
        mock_agent.run.return_value = fake_response

        graph = KnowledgeGraph(knowledge_agent=mock_agent)
        result = graph.run("What is RAG?")

        assert result["error"] is None
        assert result["agent_response"] == fake_response
        assert result["next_action"] == "end"
        mock_agent.run.assert_called_once_with("What is RAG?")

    def test_complete_graph_execution_invalid_input(self):
        mock_agent = Mock()

        graph = KnowledgeGraph(knowledge_agent=mock_agent)
        result = graph.run("   ")

        assert result["agent_response"] is None
        assert result["error"] is not None
        assert result["next_action"] == "end"
        mock_agent.run.assert_not_called()

    def test_graph_execution_without_agent(self):
        graph = KnowledgeGraph(knowledge_agent=None)
        result = graph.run("What is RAG?")

        assert result["agent_response"] is None
        assert result["error"] is not None
        assert result["next_action"] == "end"
