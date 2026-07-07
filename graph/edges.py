"""Conditional edge logic for Phase 5 graph routing."""

from graph.state import AgentState


def should_retrieve(state: AgentState) -> str:
    """Return the next route key based on current state.

    For Phase 5, knowledge queries go through retrieval by default.
    """
    if state.get("error"):
        return "response_node"

    query = (state.get("user_query") or "").lower()
    knowledge_signals = ("what", "how", "why", "when", "where", "who")

    if any(token in query for token in knowledge_signals):
        return "knowledge_agent_node"

    return "knowledge_agent_node"


def route_from_supervisor(state: AgentState) -> list[str] | str:
    """Route to selected parallel agent nodes based on supervisor decision."""
    if state.get("error"):
        return "action_agent_node"

    decision = state.get("supervisor_decision") or {}
    selected = decision.get("selected_agents", [])

    if not selected:
        return "action_agent_node"

    return selected
