"""
Base agent class for KnowledgeOS.

Provides common functionality for all AI agents including LLM access,
logging, and error handling. Agents should inherit from BaseAgent
to ensure consistent behavior and interface.
"""

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Optional

from utils.logger import logger
from llm import get_llm_client
from llm.client import LLMClient

if TYPE_CHECKING:
    from memory.manager import MemoryManager


class BaseAgent(ABC):
    """
    Base class for all KnowledgeOS agents.
    
    Provides common functionality:
    - Access to LLM client
    - Logging infrastructure
    - Input validation
    - Error handling framework
    
    All agents should inherit from this class.
    """
    
    def __init__(self, name: str, memory_manager: Optional["MemoryManager"] = None):
        """
        Initialize base agent.
        
        Args:
            name: Agent name (e.g., 'knowledge_agent', 'reasoning_agent')
        """
        self.name = name
        self.logger = logger
        self.llm_client: Optional[LLMClient] = None
        self.memory_manager: Optional["MemoryManager"] = memory_manager
        self.initialized = False
        
        logger.info(f"BaseAgent '{name}' created")

    def set_memory_manager(self, memory_manager: "MemoryManager") -> None:
        """Attach a memory manager to enable recall and persistence."""
        self.memory_manager = memory_manager
        self.logger.info(f"Memory manager attached to agent: {self.name}")

    def _recall_memory_context(self, query: str, conversation_id: str) -> dict:
        """Recall long-term and short-term memory context for a query."""
        if self.memory_manager is None:
            return {
                "memory_context": [],
                "previous_messages": [],
            }

        memories = self.memory_manager.recall(query)
        context = self.memory_manager.get_context(conversation_id)

        return {
            "memory_context": [item.content for item in memories],
            "previous_messages": context["previous_messages"],
        }

    def _remember_interaction(
        self,
        conversation_id: str,
        user_content: str,
        assistant_content: str,
        persist_long_term: bool = False,
        metadata: Optional[dict] = None,
    ) -> None:
        """Persist user/assistant interaction through MemoryManager."""
        if self.memory_manager is None:
            return

        self.memory_manager.remember(
            conversation_id=conversation_id,
            role="user",
            content=user_content,
            persist_long_term=False,
        )
        self.memory_manager.remember(
            conversation_id=conversation_id,
            role="assistant",
            content=assistant_content,
            persist_long_term=persist_long_term,
            metadata=metadata,
        )
    
    def initialize(self) -> bool:
        """
        Initialize the agent.
        
        Gets LLM client and validates initialization.
        Should be called before using the agent.
        
        Returns:
            True if initialization successful
            
        Raises:
            RuntimeError: If initialization fails
        """
        try:
            logger.info(f"Initializing agent: {self.name}")
            
            # Get LLM client
            self.llm_client = get_llm_client()
            
            if not self.llm_client.is_initialized():
                logger.warning(
                    f"Agent {self.name}: LLM client not initialized. "
                    "Agent will operate in limited mode."
                )
            
            self.initialized = True
            logger.info(f"Agent {self.name} initialized successfully")
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to initialize agent {self.name}: {str(e)}")
            raise RuntimeError(f"Agent initialization failed: {str(e)}")
    
    def is_initialized(self) -> bool:
        """
        Check if agent is initialized.
        
        Returns:
            True if agent is ready to use
        """
        return self.initialized and self.llm_client is not None
    
    def validate_input(self, user_input: str) -> bool:
        """
        Validate user input before processing.
        
        Args:
            user_input: The input to validate
            
        Returns:
            True if input is valid
            
        Raises:
            ValueError: If input is invalid
        """
        if not user_input:
            raise ValueError("Empty input provided to agent")
        
        if not isinstance(user_input, str):
            raise ValueError(f"Input must be string, got {type(user_input)}")
        
        if len(user_input.strip()) == 0:
            raise ValueError("Input is only whitespace")
        
        return True
    
    @abstractmethod
    def run(self, query: str) -> Any:
        """
        Run the agent with a query.
        
        This method must be implemented by subclasses.
        
        Args:
            query: The user query or input
            
        Returns:
            Agent response (type depends on specific agent)
            
        Raises:
            NotImplementedError: If not overridden by subclass
        """
        raise NotImplementedError("Subclasses must implement run() method")
    
    def get_info(self) -> dict:
        """
        Get agent information.
        
        Returns:
            Dictionary with agent metadata
        """
        return {
            "name": self.name,
            "initialized": self.initialized,
            "llm_ready": (
                self.llm_client is not None 
                and self.llm_client.is_initialized()
            ),
            "memory_enabled": self.memory_manager is not None,
        }
