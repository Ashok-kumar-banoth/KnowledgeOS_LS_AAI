"""Workflow assembly for the KnowledgeOS orchestration engine."""

from typing import Optional

from langgraph.graph import END, START, StateGraph

from agents.action_agent import ActionAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.reasoning_agent import ReasoningAgent
from agents.retrieval_agent import RetrievalAgent
from agents.supervisor_agent import SupervisorAgent
from agents.verification_agent import VerificationAgent
from graph.edges import route_from_supervisor, should_retrieve
from graph.nodes import (
    aggregator_node,
    action_agent_node,
    evaluation_node,
    input_node,
    knowledge_agent_node,
    reasoning_agent_node,
    response_node,
    retrieval_agent_node,
    supervisor_node,
    verification_agent_node,
)
from graph.state import AgentState
from utils.logger import logger


class KnowledgeGraph:
    """Build and execute single-agent or multi-agent orchestration graphs."""

    def __init__(
        self,
        knowledge_agent: Optional[KnowledgeAgent] = None,
        supervisor_agent: Optional[SupervisorAgent] = None,
        retrieval_agent: Optional[RetrievalAgent] = None,
        reasoning_agent: Optional[ReasoningAgent] = None,
        verification_agent: Optional[VerificationAgent] = None,
        action_agent: Optional[ActionAgent] = None,
    ):
        self.knowledge_agent = knowledge_agent
        self.supervisor_agent = supervisor_agent
        self.retrieval_agent = retrieval_agent
        self.reasoning_agent = reasoning_agent
        self.verification_agent = verification_agent
        self.action_agent = action_agent
        self.workflow = StateGraph(AgentState)
        self.app = None
        self.mode = self._detect_mode()

    def _detect_mode(self) -> str:
        """Detect if workflow should run in single-agent or multi-agent mode."""
        if all(
            agent is not None
            for agent in (
                self.supervisor_agent,
                self.retrieval_agent,
                self.reasoning_agent,
                self.verification_agent,
            )
        ):
            return "multi"

        return "single"

    def build(self):
        """Create graph nodes, edges, and compile the workflow."""
        logger.info(f"KnowledgeGraph: building {self.mode} workflow")

        if self.mode == "multi":
            self._build_multi_agent_workflow()
        else:
            self._build_single_agent_workflow()

        self.app = self.workflow.compile()
        logger.info("KnowledgeGraph: workflow compiled")
        return self.app

    def _build_single_agent_workflow(self) -> None:
        """Build the original single-agent workflow (Phase 5 compatibility)."""
        self.workflow.add_node("input_node", input_node)
        self.workflow.add_node(
            "knowledge_agent_node",
            lambda state: knowledge_agent_node(state, self.knowledge_agent),
        )
        self.workflow.add_node("evaluation_node", evaluation_node)
        self.workflow.add_node("response_node", response_node)

        self.workflow.add_edge(START, "input_node")
        self.workflow.add_conditional_edges(
            "input_node",
            should_retrieve,
            {
                "knowledge_agent_node": "knowledge_agent_node",
                "response_node": "response_node",
            },
        )
        self.workflow.add_edge("knowledge_agent_node", "evaluation_node")
        self.workflow.add_edge("evaluation_node", "response_node")
        self.workflow.add_edge("response_node", END)

    def _build_multi_agent_workflow(self) -> None:
        """Build the Phase 6 multi-agent workflow with supervisor routing."""
        self.workflow.add_node("input_node", input_node)
        self.workflow.add_node(
            "supervisor_node",
            lambda state: supervisor_node(state, self.supervisor_agent),
        )
        self.workflow.add_node(
            "retrieval_agent_node",
            lambda state: retrieval_agent_node(state, self.retrieval_agent),
        )
        self.workflow.add_node(
            "reasoning_agent_node",
            lambda state: reasoning_agent_node(state, self.reasoning_agent),
        )
        self.workflow.add_node(
            "verification_agent_node",
            lambda state: verification_agent_node(state, self.verification_agent),
        )
        self.workflow.add_node(
            "action_agent_node",
            lambda state: action_agent_node(state, self.action_agent),
        )
        self.workflow.add_node("aggregator_node", aggregator_node)
        self.workflow.add_node("evaluation_node", evaluation_node)
        self.workflow.add_node("response_node", response_node)

        self.workflow.add_edge(START, "input_node")
        self.workflow.add_edge("input_node", "supervisor_node")
        self.workflow.add_conditional_edges(
            "supervisor_node",
            route_from_supervisor,
            {
                "retrieval_agent_node": "retrieval_agent_node",
                "reasoning_agent_node": "reasoning_agent_node",
                "verification_agent_node": "verification_agent_node",
                "action_agent_node": "action_agent_node",
            },
        )

        self.workflow.add_edge("retrieval_agent_node", "action_agent_node")
        self.workflow.add_edge("reasoning_agent_node", "action_agent_node")
        self.workflow.add_edge("verification_agent_node", "action_agent_node")
        self.workflow.add_edge("action_agent_node", "aggregator_node")
        self.workflow.add_edge("aggregator_node", "evaluation_node")
        self.workflow.add_edge("evaluation_node", "response_node")
        self.workflow.add_edge("response_node", END)

    def run(self, user_query: str, conversation_id: str = "default") -> AgentState:
        """Execute the compiled graph for a query and return final state."""
        import time

        if self.app is None:
            self.build()

        start_time = time.time()

        initial_state: AgentState = {
            "user_query": user_query,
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
            "tool_request": None,
            "tool_result": None,
            "action_output": None,
            "conversation_id": conversation_id,
            "memory_context": [],
            "previous_messages": [],
            "evaluation_result": None,
            "quality_score": 0.5,
            "agent_metrics": None,
        }

        logger.info("KnowledgeGraph: starting workflow execution")
        result = self.app.invoke(initial_state)

        # Calculate execution time
        execution_time = time.time() - start_time
        result["execution_time"] = execution_time

        logger.info(
            f"KnowledgeGraph: workflow execution complete in {execution_time:.2f}s, "
            f"quality_score={result.get('quality_score', 0.5):.2f}"
        )
        return result
