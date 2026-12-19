"""Tests for Phase 7 ActionAgent and graph action execution node."""

from unittest.mock import MagicMock

from agents.action_agent import ActionAgent
from graph.nodes import action_agent_node
from graph.state import AgentState
from tools.registry import ToolRegistry


def make_state(query: str = "Search RAG patterns") -> AgentState:
    """Create state payload for action node tests."""
    return {
        "user_query": query,
        "context": [],
        "agent_response": None,
        "next_action": "input_node",
        "error": None,
        "retrieved_documents": [],
        "retrieval_output": {
            "sources": ["doc1.pdf"],
            "context": "ctx",
            "count": 1,
        },
        "reasoning_output": {"analysis": "Reasoned response", "used_context": True},
        "verification_output": {"verification": "Verified", "confidence": 0.9},
        "final_answer": "",
        "supervisor_decision": None,
        "tool_request": None,
        "tool_result": None,
        "action_output": None,
    }


class TestActionAgent:
    """Validate ActionAgent tool selection and execution."""

    def test_action_agent_explicit_tool(self):
        mock_registry = MagicMock(spec=ToolRegistry)
        mock_registry.list_tools.return_value = [
            {"name": "search_tool", "description": "mock"},
            {"name": "file_tool", "description": "mock"},
            {"name": "database_tool", "description": "mock"},
        ]
        mock_registry.execute_tool.return_value = {
            "success": True,
            "tool": "search_tool",
            "results": [{"title": "x"}],
        }

        agent = ActionAgent(registry=mock_registry)
        result = agent.run(
            {
                "tool_name": "search_tool",
                "action": "search",
                "query": "rag",
            }
        )

        assert result["success"] is True
        assert result["tool_name"] == "search_tool"
        mock_registry.execute_tool.assert_called_once()

    def test_action_agent_heuristic_selection(self):
        agent = ActionAgent()
        result = agent.run("search for langgraph routing")

        assert result["success"] is True
        assert result["tool_name"] == "search_tool"
        assert result["tool_result"] is not None


class TestActionNode:
    """Validate action agent graph node behavior."""

    def test_action_agent_node_execution(self):
        state = make_state()

        action_agent = MagicMock()
        action_agent.run.return_value = {
            "tool_name": "search_tool",
            "tool_request": {"action": "search", "query": "rag"},
            "tool_result": {"success": True, "results": [{"title": "RAG"}]},
            "success": True,
            "error": None,
        }

        updated = action_agent_node(state, action_agent=action_agent)

        assert updated["action_output"]["success"] is True
        assert updated["tool_request"]["action"] == "search"
        assert updated["tool_result"]["success"] is True

    def test_action_agent_node_without_agent(self):
        state = make_state()

        updated = action_agent_node(state, action_agent=None)

        assert updated["action_output"]["skipped"] is True
        assert updated["tool_result"] is None


def test_legacy_graph_does_not_implicitly_write():
    state = make_state("Save a report")
    agent = MagicMock()
    updated = action_agent_node(state, action_agent=agent)
    assert updated["action_output"]["approval_required"] is True
    agent.run.assert_not_called()
