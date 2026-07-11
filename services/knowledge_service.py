"""
Knowledge service layer for API integration.

Manages the KnowledgeGraph workflow and provides a clean interface
for the API layer to execute queries and retrieve results.
"""

import asyncio
import time
from typing import Optional, Dict, Any, List

from utils.logger import logger
from graph.workflow import KnowledgeGraph
from agents.knowledge_agent import KnowledgeAgent
from agents.supervisor_agent import SupervisorAgent
from agents.retrieval_agent import RetrievalAgent
from agents.reasoning_agent import ReasoningAgent
from agents.verification_agent import VerificationAgent
from agents.action_agent import ActionAgent
from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStoreManager
from memory import MemoryManager


class KnowledgeService:
    """
    Service layer for knowledge processing.
    
    Manages initialization and execution of the multi-agent LangGraph workflow.
    Provides async interface for API endpoints.
    """
    
    def __init__(self):
        """Initialize the knowledge service."""
        self.graph: Optional[KnowledgeGraph] = None
        self.memory_manager: Optional[MemoryManager] = None
        self.initialized = False
    
    async def initialize(self) -> bool:
        """
        Initialize all components of the knowledge system.
        
        Sets up agents, vector store, memory, and workflow.
        
        Returns:
            bool: True if initialization successful, False otherwise
        """
        try:
            logger.info("Initializing KnowledgeService...")
            
            # Initialize vector store
            logger.info("Initializing vector store...")
            vector_store = VectorStoreManager()

            if vector_store.db_path.exists():
                faiss_index_files = [
                    vector_store.db_path / "index.faiss",
                    vector_store.db_path / "index.pkl",
                ]
                if any(path.exists() for path in faiss_index_files):
                    embedding_manager = EmbeddingManager()
                    vector_store = VectorStoreManager(embeddings=embedding_manager, db_path=str(vector_store.db_path))
                    logger.info("Loading existing vector store...")
                    try:
                        vector_store.load()
                        logger.info("Vector store loaded successfully.")
                    except FileNotFoundError:
                        logger.warning("No existing vector store found.")
                    except Exception as exc:
                        logger.warning(f"Failed to load existing vector store: {exc}")
                else:
                    logger.warning("No existing vector store found.")
            else:
                logger.warning("No existing vector store found.")
            
            # Initialize memory manager
            logger.info("Initializing memory manager...")
            self.memory_manager = MemoryManager()
            
            # Initialize all agents
            logger.info("Initializing agents...")
            supervisor = SupervisorAgent()
            retrieval = RetrievalAgent(vector_store=vector_store)
            reasoning = ReasoningAgent()
            verification = VerificationAgent()
            action = ActionAgent()
            knowledge_agent = KnowledgeAgent(vector_store=vector_store)
            
            # Set memory manager for agents
            for agent in [supervisor, retrieval, reasoning, verification, action, knowledge_agent]:
                agent.set_memory_manager(self.memory_manager)
            
            # Initialize agents
            supervisor.initialize()
            retrieval.initialize()
            reasoning.initialize()
            verification.initialize()
            action.initialize()
            knowledge_agent.initialize()
            
            logger.info("All agents initialized")
            
            # Build knowledge graph
            logger.info("Building knowledge graph...")
            self.graph = KnowledgeGraph(
                supervisor_agent=supervisor,
                retrieval_agent=retrieval,
                reasoning_agent=reasoning,
                verification_agent=verification,
                action_agent=action,
                knowledge_agent=knowledge_agent,
            )
            
            # Compile the graph
            self.graph.build()
            logger.info("Knowledge graph compiled")
            
            self.initialized = True
            logger.info("KnowledgeService initialization complete")
            return True
        
        except Exception as e:
            logger.error(f"Failed to initialize KnowledgeService: {str(e)}", exc_info=True)
            self.initialized = False
            return False
    
    async def process_query(
        self,
        query: str,
        conversation_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Process a user query through the knowledge system.
        
        Executes the LangGraph workflow with the provided query.
        Handles errors gracefully and returns structured result.
        
        Args:
            query: User query string
            conversation_id: Optional conversation ID for context tracking
        
        Returns:
            Dict containing:
            - answer: Response text
            - sources: List of retrieved documents
            - quality_score: Evaluation score (0.0-1.0)
            - execution_time: Time taken in seconds
            - conversation_id: Conversation tracking ID
            - metadata: Additional information
        
        Raises:
            RuntimeError: If service not initialized
        """
        if not self.initialized or self.graph is None:
            raise RuntimeError("KnowledgeService not initialized")
        
        start_time = time.time()
        
        try:
            logger.info(f"Processing query: {query[:100]}...")
            
            # Recall any relevant memory context
            memory_context = ""
            if self.memory_manager:
                try:
                    memories = self.memory_manager.recall(query, limit=3)
                    if memories:
                        memory_context = " ".join([m.content for m in memories])
                        logger.debug(f"Recalled {len(memories)} memory items")
                except Exception as e:
                    logger.warning(f"Failed to recall memory: {str(e)}")
            
            # Prepare conversation ID
            if not conversation_id:
                conversation_id = f"conv_{int(time.time())}"
            
            # Execute workflow
            logger.debug("Executing LangGraph workflow...")
            result = await asyncio.to_thread(
                self.graph.run,
                query,
                conversation_id=conversation_id,
            )
            
            execution_time = time.time() - start_time
            
            # Extract key fields from result
            answer = result.get("final_answer") or result.get("agent_response", "No answer generated")
            sources = result.get("retrieved_documents", [])
            quality_score = result.get("quality_score", 0.5)
            
            # Store interaction in memory if available
            if self.memory_manager:
                try:
                    self.memory_manager.remember(
                        content=f"Q: {query}\nA: {answer[:200]}",
                        metadata={"query": query, "score": quality_score},
                    )
                except Exception as e:
                    logger.warning(f"Failed to store memory: {str(e)}")
            
            logger.info(
                f"Query processed successfully: score={quality_score:.2f}, "
                f"time={execution_time:.2f}s"
            )
            
            return {
                "answer": answer,
                "sources": sources,
                "quality_score": quality_score,
                "execution_time": execution_time,
                "conversation_id": conversation_id,
                "metadata": {
                    "error": result.get("error"),
                    "agent_metrics": result.get("agent_metrics"),
                    "evaluation_result": result.get("evaluation_result"),
                },
            }
        
        except Exception as e:
            logger.error(f"Query processing failed: {str(e)}", exc_info=True)
            execution_time = time.time() - start_time
            
            return {
                "answer": f"Error processing query: {str(e)}",
                "sources": [],
                "quality_score": 0.0,
                "execution_time": execution_time,
                "conversation_id": conversation_id or "error",
                "metadata": {
                    "error": str(e),
                },
            }
    
    async def health_check(self) -> Dict[str, Any]:
        """
        Perform a health check on the service.
        
        Returns:
            Dict with health status and component information
        """
        try:
            return {
                "status": "healthy" if self.initialized else "not_ready",
                "initialized": self.initialized,
                "components": {
                    "graph": self.graph is not None,
                    "memory": self.memory_manager is not None,
                },
            }
        except Exception as e:
            logger.error(f"Health check failed: {str(e)}")
            return {
                "status": "unhealthy",
                "error": str(e),
            }
