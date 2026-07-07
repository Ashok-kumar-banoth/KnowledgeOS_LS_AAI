"""
Knowledge Agent for KnowledgeOS.

Combines LLM generation with RAG retrieval to provide knowledge-grounded
answers to user queries. The agent retrieves relevant context from a
knowledge base and uses it to generate accurate, cited responses.
"""

from typing import TYPE_CHECKING, Optional

from utils.logger import logger
from llm.schemas import AgentResponse
from llm.prompts import get_prompt
from rag.retriever import KnowledgeRetriever
from rag.vector_store import VectorStoreManager
from agents.base_agent import BaseAgent

if TYPE_CHECKING:
    from memory.manager import MemoryManager


class KnowledgeAgent(BaseAgent):
    """
    Knowledge-grounded AI agent.
    
    Workflow:
    1. Validate user query
    2. Retrieve relevant context from knowledge base
    3. Construct grounded prompt with context
    4. Generate answer using LLM
    5. Return structured response with sources
    
    The agent never generates answers without knowledge base support,
    reducing hallucinations and improving reliability.
    """
    
    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        retrieval_k: int = 4,
        memory_manager: Optional["MemoryManager"] = None,
    ):
        """
        Initialize Knowledge Agent.
        
        Args:
            vector_store: VectorStoreManager instance with loaded vector store
            retrieval_k: Number of documents to retrieve per query (default: 4)
        """
        super().__init__(name="knowledge_agent", memory_manager=memory_manager)
        
        self.vector_store = vector_store
        self.retriever: Optional[KnowledgeRetriever] = None
        self.retrieval_k = retrieval_k
        
        logger.info(
            f"KnowledgeAgent created with retrieval_k={retrieval_k}"
        )
    
    def initialize(self) -> bool:
        """
        Initialize Knowledge Agent.
        
        Sets up LLM client and retriever.
        
        Returns:
            True if initialization successful
        """
        try:
            # Initialize base (LLM)
            super().initialize()
            
            # Initialize retriever
            if self.vector_store is None:
                logger.warning("KnowledgeAgent: No vector store provided")
                self.retriever = None
            else:
                self.retriever = KnowledgeRetriever(
                    vector_store=self.vector_store
                )
                logger.info("KnowledgeAgent retriever initialized")
            
            return True
            
        except Exception as e:
            logger.error(f"KnowledgeAgent initialization failed: {str(e)}")
            raise
    
    def run(self, query: str, conversation_id: str = "default") -> AgentResponse:
        """
        Answer a user query using knowledge base.
        
        Workflow:
        1. Validate input
        2. Retrieve relevant documents
        3. Create context-aware prompt
        4. Generate answer
        5. Return structured response
        
        Args:
            query: User question or query
            
        Returns:
            AgentResponse with answer, sources, and confidence
            
        Raises:
            ValueError: If query is invalid
            RuntimeError: If agent not initialized or retrieval fails
        """
        try:
            logger.info(f"Processing query: {query[:50]}...")
            
            # Step 1: Validate input
            self.validate_input(query)
            
            # Step 2: Recall memory context
            logger.info("Step 1: Recalling memory context...")
            recalled = self._recall_memory_context(query, conversation_id)

            # Step 3: Retrieve relevant documents
            logger.info("Step 2: Retrieving context from knowledge base...")
            retrieved_docs = self._retrieve_context(query)
            
            # Step 4: Create grounded prompt
            logger.info("Step 3: Creating context-aware prompt...")
            context_text = self._format_context(retrieved_docs)
            prompt = self._create_prompt(
                query,
                context_text,
                memory_context=recalled["memory_context"],
                previous_messages=recalled["previous_messages"],
            )
            
            # Step 5: Generate answer
            logger.info("Step 4: Generating answer with LLM...")
            answer = self._generate_answer(prompt)
            
            # Step 6: Create structured response
            logger.info("Step 5: Creating structured response...")
            response = self._create_response(
                answer=answer,
                documents=retrieved_docs,
                query=query,
            )

            self._remember_interaction(
                conversation_id=conversation_id,
                user_content=query,
                assistant_content=response.answer,
                persist_long_term=response.confidence >= 0.85,
                metadata={
                    "sources": response.sources,
                    "confidence": response.confidence,
                    "agent": self.name,
                },
            )
            
            logger.info(f"Query processing complete. Confidence: {response.confidence}")
            
            return response
            
        except Exception as e:
            logger.error(f"Query processing failed: {str(e)}")
            raise
    
    def _retrieve_context(self, query: str) -> list:
        """
        Retrieve relevant documents from knowledge base.
        
        Args:
            query: User query
            
        Returns:
            List of relevant documents
            
        Raises:
            RuntimeError: If retrieval fails
        """
        if self.retriever is None or not self.vector_store.is_initialized():
            raise RuntimeError("Vector store not initialized for retrieval")
        
        try:
            documents = self.retriever.retrieve(query, k=self.retrieval_k)
            logger.info(f"Retrieved {len(documents)} documents")
            return documents
        except Exception as e:
            logger.error(f"Document retrieval failed: {str(e)}")
            raise RuntimeError(f"Failed to retrieve context: {str(e)}")
    
    def _format_context(self, documents: list) -> str:
        """
        Format retrieved documents into context string.
        
        Args:
            documents: List of retrieved Document objects
            
        Returns:
            Formatted context string
        """
        if not documents:
            return "[No context available]"
        
        formatted = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source_file", "Unknown")
            formatted.append(
                f"[Source {i}: {source}]\n{doc.page_content}"
            )
        
        return "\n\n---\n\n".join(formatted)
    
    def _create_prompt(
        self,
        query: str,
        context: str,
        memory_context: list[str] | None = None,
        previous_messages: list[dict] | None = None,
    ) -> str:
        """
        Create prompt combining query and context.
        
        Args:
            query: User query
            context: Retrieved context
            
        Returns:
            Complete prompt for LLM
        """
        knowledge_agent_prompt = get_prompt("knowledge_agent")
        
        memory_text = "\n".join(memory_context or []) or "[No relevant long-term memory]"
        previous_text = "\n".join(
            f"{item.get('role', 'unknown')}: {item.get('content', '')}"
            for item in (previous_messages or [])
        ) or "[No previous messages]"

        prompt = f"""{knowledge_agent_prompt}

    MEMORY CONTEXT:
    {memory_text}

    PREVIOUS CONVERSATION:
    {previous_text}

KNOWLEDGE BASE CONTEXT:
{context}

USER QUERY:
{query}

Please provide a clear, accurate answer based on the knowledge base context above."""
        
        return prompt
    
    def _generate_answer(self, prompt: str) -> str:
        """
        Generate answer using LLM.
        
        Args:
            prompt: Complete prompt for LLM
            
        Returns:
            Generated answer
            
        Raises:
            RuntimeError: If LLM generation fails
        """
        if self.llm_client is None or not self.llm_client.is_initialized():
            raise RuntimeError("LLM client not initialized")
        
        try:
            response = self.llm_client.generate(prompt)
            logger.info("LLM generation successful")
            return response.content
        except Exception as e:
            logger.error(f"LLM generation failed: {str(e)}")
            raise RuntimeError(f"Failed to generate answer: {str(e)}")
    
    def _create_response(
        self,
        answer: str,
        documents: list,
        query: str,
    ) -> AgentResponse:
        """
        Create structured agent response.
        
        Args:
            answer: Generated answer text
            documents: Retrieved documents used
            query: Original user query
            
        Returns:
            AgentResponse with answer, sources, confidence, metadata
        """
        # Extract sources
        sources = [
            doc.metadata.get("source_file", "Unknown")
            for doc in documents
        ]
        unique_sources = list(set(sources))
        
        # Determine confidence based on number of sources
        confidence = min(0.95, 0.7 + (len(documents) * 0.05))
        
        # Create response
        response = AgentResponse(
            answer=answer,
            sources=unique_sources,
            confidence=confidence,
            metadata={
                "documents_retrieved": len(documents),
                "query_length": len(query),
                "answer_length": len(answer),
            },
        )
        
        return response
    
    def set_vector_store(self, vector_store: VectorStoreManager) -> None:
        """
        Set or update the vector store.
        
        Args:
            vector_store: New VectorStoreManager instance
        """
        self.vector_store = vector_store
        self.retriever = KnowledgeRetriever(vector_store=vector_store)
        logger.info("Vector store updated for KnowledgeAgent")
    
    def get_status(self) -> dict:
        """
        Get agent status information.
        
        Returns:
            Dictionary with status details
        """
        status = super().get_info()
        status.update({
            "retriever_ready": (
                self.retriever is not None 
                and self.vector_store is not None 
                and self.vector_store.is_initialized()
            ),
            "retrieval_k": self.retrieval_k,
        })
        return status
