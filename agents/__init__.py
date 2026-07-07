"""
Agents module for KnowledgeOS.

Contains AI agents that combine reasoning, retrieval, and generation
capabilities to solve tasks intelligently.

Phase 4 (Current):
- BaseAgent: Abstract base class for all agents
- KnowledgeAgent: Knowledge-grounded question answering agent

Future Phases:
- ReasoningAgent: Complex reasoning and problem-solving
- AnalysisAgent: Data analysis and insights
- SupervisorAgent: Multi-agent coordination
"""

from agents.base_agent import BaseAgent
from agents.action_agent import ActionAgent
from agents.knowledge_agent import KnowledgeAgent
from agents.reasoning_agent import ReasoningAgent
from agents.retrieval_agent import RetrievalAgent
from agents.supervisor_agent import SupervisorAgent
from agents.verification_agent import VerificationAgent

__all__ = [
    "BaseAgent",
    "ActionAgent",
    "KnowledgeAgent",
    "SupervisorAgent",
    "RetrievalAgent",
    "ReasoningAgent",
    "VerificationAgent",
]
