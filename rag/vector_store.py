"""
Vector database management for RAG pipeline.

Manages FAISS vector index for storing and retrieving embeddings.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Any
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from utils.logger import logger
from config.settings import settings
from rag.embeddings import EmbeddingManager


class VectorStoreManager:
    """
    Manage FAISS vector store.
    
    Creates, saves, loads, and searches vector embeddings.
    """
    
    def __init__(
        self,
        embeddings: Optional[EmbeddingManager] = None,
        db_path: Optional[str] = None,
    ):
        """
        Initialize vector store manager.
        
        Args:
            embeddings: EmbeddingManager instance
            db_path: Path to vector store (from config if not provided)
        """
        self.embeddings = embeddings
        self.db_path = Path(db_path or settings.vector_db_path)
        self.vector_store: Optional[FAISS] = None
        
        # Create directory if needed
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Initialized VectorStoreManager with path: {self.db_path}")
    
    def create(self, documents: List[Document]) -> bool:
        """
        Create vector store from documents.
        
        Args:
            documents: List of Document objects with content
            
        Returns:
            True if successful
            
        Raises:
            ValueError: If documents is empty
            RuntimeError: If embeddings not initialized
        """
        if not documents:
            raise ValueError("Cannot create vector store from empty documents")
        
        if not self.embeddings or not self.embeddings.is_initialized():
            raise RuntimeError("Embeddings not initialized")
        
        try:
            logger.info(f"Creating vector store from {len(documents)} documents")
            
            # Create FAISS index
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            self.vector_store = FAISS.from_texts(
                texts=texts,
                embedding=self.embeddings.embeddings,
                metadatas=metadatas,
            )
            
            logger.info("Vector store created successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to create vector store: {str(e)}")
            raise
    
    def add_documents(self, documents: List[Document]) -> bool:
        """
        Add documents to existing vector store.
        
        Args:
            documents: List of Document objects to add
            
        Returns:
            True if successful
            
        Raises:
            RuntimeError: If vector store not initialized
        """
        if not documents:
            logger.warning("No documents to add")
            return False
        
        if self.vector_store is None:
            raise RuntimeError("Vector store not initialized. Call create() first.")
        
        try:
            logger.info(f"Adding {len(documents)} documents to vector store")
            
            texts = [doc.page_content for doc in documents]
            metadatas = [doc.metadata for doc in documents]
            
            self.vector_store.add_texts(texts, metadatas)
            
            logger.info("Documents added successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to add documents: {str(e)}")
            raise
    
    def search(
        self,
        query: str,
        k: int = 4,
    ) -> List[Tuple[Document, float]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query text
            k: Number of results to return
            
        Returns:
            List of (Document, similarity_score) tuples
            
        Raises:
            RuntimeError: If vector store not initialized
        """
        if not query or not query.strip():
            raise ValueError("Cannot search with empty query")
        
        if self.vector_store is None:
            raise RuntimeError("Vector store not initialized")
        
        try:
            logger.debug(f"Searching for: {query[:50]}...")
            
            results = self.vector_store.similarity_search_with_score(query, k=k)
            
            logger.debug(f"Found {len(results)} results")
            return results
            
        except Exception as e:
            logger.error(f"Search failed: {str(e)}")
            raise
    
    def save(self) -> bool:
        """
        Save vector store to disk.
        
        Returns:
            True if successful
            
        Raises:
            RuntimeError: If vector store not initialized
        """
        if self.vector_store is None:
            raise RuntimeError("Vector store not initialized")
        
        try:
            logger.info(f"Saving vector store to {self.db_path}")
            
            self.vector_store.save_local(str(self.db_path))
            
            logger.info("Vector store saved successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to save vector store: {str(e)}")
            raise
    
    def load(self) -> bool:
        """
        Load vector store from disk.
        
        Returns:
            True if successful
            
        Raises:
            FileNotFoundError: If vector store not found
            RuntimeError: If embeddings not initialized
        """
        if not self.db_path.exists():
            raise FileNotFoundError(f"Vector store not found at {self.db_path}")
        
        if not self.embeddings or not self.embeddings.is_initialized():
            raise RuntimeError("Embeddings not initialized")
        
        try:
            logger.info(f"Loading vector store from {self.db_path}")
            
            self.vector_store = FAISS.load_local(
                str(self.db_path),
                self.embeddings.embeddings,
                allow_dangerous_deserialization=True,
            )
            
            logger.info("Vector store loaded successfully")
            return True
            
        except Exception as e:
            logger.error(f"Failed to load vector store: {str(e)}")
            raise
    
    def is_initialized(self) -> bool:
        """
        Check if vector store is initialized.
        
        Returns:
            True if vector store exists
        """
        return self.vector_store is not None
    
    def get_info(self) -> dict:
        """
        Get information about vector store.
        
        Returns:
            Dictionary with store information
        """
        return {
            "initialized": self.is_initialized(),
            "path": str(self.db_path),
            "path_exists": self.db_path.exists(),
        }


class VectorStore(VectorStoreManager):
    """Backward-compatible alias used by API and legacy imports."""

    pass


__all__ = ["VectorStoreManager", "VectorStore"]
