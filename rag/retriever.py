"""
Retriever for RAG pipeline.

Retrieves relevant documents from vector store based on queries.
"""

from typing import List, Optional
from langchain_core.documents import Document

from utils.logger import logger
from rag.vector_store import VectorStoreManager


class KnowledgeRetriever:
    """
    Retrieve relevant documents from vector store.
    
    Performs similarity search and returns contextually relevant chunks.
    """
    
    def __init__(self, vector_store: Optional[VectorStoreManager] = None):
        """
        Initialize knowledge retriever.
        
        Args:
            vector_store: VectorStoreManager instance
        """
        self.vector_store = vector_store
        logger.info("Initialized KnowledgeRetriever")
    
    def retrieve(
        self,
        query: str,
        k: int = 4,
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query text
            k: Number of documents to retrieve
            
        Returns:
            List of relevant Document objects
            
        Raises:
            ValueError: If query is empty
            RuntimeError: If vector store not initialized
            
        Example:
            >>> retriever = KnowledgeRetriever(vector_store)
            >>> docs = retriever.retrieve("What is machine learning?")
            >>> for doc in docs:
            ...     print(doc.page_content)
        """
        if not query or not query.strip():
            raise ValueError("Cannot retrieve with empty query")
        
        if not self.vector_store or not self.vector_store.is_initialized():
            raise RuntimeError("Vector store not initialized")
        
        try:
            logger.info(f"Retrieving {k} documents for query: {query[:50]}...")
            
            # Search vector store
            results = self.vector_store.search(query, k=k)
            
            # Extract documents
            documents = [doc for doc, _ in results]
            
            logger.info(f"Retrieved {len(documents)} documents")
            
            return documents
            
        except Exception as e:
            logger.error(f"Retrieval failed: {str(e)}")
            raise
    
    def retrieve_with_scores(
        self,
        query: str,
        k: int = 4,
    ) -> List[tuple[Document, float]]:
        """
        Retrieve documents with similarity scores.
        
        Args:
            query: User query text
            k: Number of documents to retrieve
            
        Returns:
            List of (Document, similarity_score) tuples
            
        Example:
            >>> retriever = KnowledgeRetriever(vector_store)
            >>> results = retriever.retrieve_with_scores("topic")
            >>> for doc, score in results:
            ...     print(f"Score: {score}, Content: {doc.page_content[:50]}")
        """
        if not query or not query.strip():
            raise ValueError("Cannot retrieve with empty query")
        
        if not self.vector_store or not self.vector_store.is_initialized():
            raise RuntimeError("Vector store not initialized")
        
        try:
            logger.info(f"Retrieving {k} scored documents for query")
            
            results = self.vector_store.search(query, k=k)
            
            logger.info(f"Retrieved {len(results)} scored documents")
            
            return results
            
        except Exception as e:
            logger.error(f"Scored retrieval failed: {str(e)}")
            raise
    
    def format_retrieved_context(
        self,
        documents: List[Document],
        separator: str = "\n---\n",
    ) -> str:
        """
        Format retrieved documents into context string.
        
        Args:
            documents: List of retrieved documents
            separator: Separator between documents
            
        Returns:
            Formatted context string
            
        Example:
            >>> docs = retriever.retrieve("query")
            >>> context = retriever.format_retrieved_context(docs)
            >>> print(context)
        """
        if not documents:
            return ""
        
        try:
            formatted_parts = []
            
            for i, doc in enumerate(documents, 1):
                # Add source information
                source = doc.metadata.get("source_file", "Unknown")
                part = f"[Source: {source}]\n{doc.page_content}"
                formatted_parts.append(part)
            
            return separator.join(formatted_parts)
            
        except Exception as e:
            logger.error(f"Failed to format context: {str(e)}")
            raise
    
    def get_stats(self) -> dict:
        """
        Get retriever statistics.
        
        Returns:
            Dictionary with retriever information
        """
        return {
            "vector_store_initialized": (
                self.vector_store and self.vector_store.is_initialized()
            ),
        }
