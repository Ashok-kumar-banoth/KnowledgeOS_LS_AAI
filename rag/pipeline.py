"""
RAG Pipeline for KnowledgeOS.

Combines document loading, chunking, embedding, and retrieval
into a complete pipeline for knowledge ingestion and retrieval.
"""

from typing import List, Optional
from langchain_core.documents import Document

from utils.logger import logger
from config.settings import settings
from rag.loaders import DocumentLoader
from rag.splitter import TextSplitter
from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStoreManager
from rag.retriever import KnowledgeRetriever


class RAGPipeline:
    """
    Complete RAG pipeline for knowledge management.
    
    Orchestrates:
    1. Document loading
    2. Text chunking
    3. Embedding generation
    4. Vector storage
    5. Similarity-based retrieval
    """
    
    def __init__(
        self,
        document_path: Optional[str] = None,
        vector_db_path: Optional[str] = None,
    ):
        """
        Initialize RAG pipeline.
        
        Args:
            document_path: Path to documents (from config if not provided)
            vector_db_path: Path to vector store (from config if not provided)
        """
        logger.info("Initializing RAG Pipeline")
        
        # Initialize components
        self.loader = DocumentLoader(document_path)
        self.splitter = TextSplitter()
        self.embeddings = EmbeddingManager()
        self.vector_store = VectorStoreManager(
            embeddings=self.embeddings,
            db_path=vector_db_path,
        )
        self.retriever = KnowledgeRetriever(vector_store=self.vector_store)
        
        self.loaded_documents: List[Document] = []
        self.chunks: List[Document] = []
        
        logger.info("RAG Pipeline initialized successfully")
    
    def ingest_documents(self, path: Optional[str] = None) -> int:
        """
        Ingest documents into the knowledge base.
        
        Pipeline:
        1. Load documents
        2. Split into chunks
        3. Create embeddings
        4. Store in vector database
        
        Args:
            path: Optional specific path to ingest
            
        Returns:
            Number of chunks ingested
            
        Example:
            >>> pipeline = RAGPipeline()
            >>> count = pipeline.ingest_documents()
            >>> print(f"Ingested {count} chunks")
        """
        try:
            logger.info("Starting document ingestion pipeline")
            
            # Step 1: Load documents
            logger.info("Step 1: Loading documents...")
            self.loaded_documents = self.loader.load_documents(path)
            
            if not self.loaded_documents:
                logger.warning("No documents loaded")
                return 0
            
            logger.info(f"Loaded {len(self.loaded_documents)} documents")
            
            # Step 2: Split documents
            logger.info("Step 2: Splitting documents into chunks...")
            self.chunks = self.splitter.split_documents(self.loaded_documents)
            
            if not self.chunks:
                logger.warning("No chunks created")
                return 0
            
            logger.info(f"Created {len(self.chunks)} chunks")
            
            # Step 3: Create vector store
            logger.info("Step 3: Creating vector embeddings and store...")
            self.vector_store.create(self.chunks)
            
            # Step 4: Save vector store
            logger.info("Step 4: Saving vector store...")
            self.vector_store.save()
            
            logger.info(f"Document ingestion complete: {len(self.chunks)} chunks")
            
            return len(self.chunks)
            
        except Exception as e:
            logger.error(f"Document ingestion failed: {str(e)}")
            raise
    
    def retrieve_context(
        self,
        query: str,
        k: int = 4,
    ) -> str:
        """
        Retrieve relevant context for a query.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            Formatted context string
            
        Example:
            >>> pipeline = RAGPipeline()
            >>> context = pipeline.retrieve_context("How does X work?")
            >>> print(context)
        """
        if not query or not query.strip():
            raise ValueError("Cannot retrieve with empty query")
        
        try:
            logger.info(f"Retrieving context for query: {query[:50]}...")
            
            # Retrieve documents
            documents = self.retriever.retrieve(query, k=k)
            
            if not documents:
                logger.warning("No documents retrieved")
                return ""
            
            # Format context
            context = self.retriever.format_retrieved_context(documents)
            
            logger.info(f"Retrieved and formatted context ({len(context)} chars)")
            
            return context
            
        except Exception as e:
            logger.error(f"Context retrieval failed: {str(e)}")
            raise
    
    def retrieve_documents(
        self,
        query: str,
        k: int = 4,
    ) -> List[Document]:
        """
        Retrieve relevant documents for a query.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            
        Returns:
            List of relevant Document objects
        """
        return self.retriever.retrieve(query, k=k)
    
    def load_existing_store(self) -> bool:
        """
        Load existing vector store from disk.
        
        Returns:
            True if successful
            
        Example:
            >>> pipeline = RAGPipeline()
            >>> if pipeline.load_existing_store():
            ...     context = pipeline.retrieve_context("query")
        """
        try:
            logger.info("Loading existing vector store")
            self.vector_store.load()
            logger.info("Vector store loaded successfully")
            return True
        except FileNotFoundError:
            logger.warning("No existing vector store found")
            return False
        except Exception as e:
            logger.error(f"Failed to load vector store: {str(e)}")
            raise
    
    def get_status(self) -> dict:
        """
        Get pipeline status.
        
        Returns:
            Dictionary with component statuses
        """
        return {
            "embeddings_initialized": self.embeddings.is_initialized(),
            "vector_store_initialized": self.vector_store.is_initialized(),
            "documents_loaded": len(self.loaded_documents),
            "chunks_created": len(self.chunks),
            "vector_store_info": self.vector_store.get_info(),
        }
    
    def reset(self) -> None:
        """Reset pipeline state."""
        logger.info("Resetting RAG Pipeline")
        self.loaded_documents = []
        self.chunks = []
        self.vector_store = VectorStoreManager(embeddings=self.embeddings)
        self.retriever = KnowledgeRetriever(vector_store=self.vector_store)
        logger.info("Pipeline reset complete")
