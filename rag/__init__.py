"""
RAG (Retrieval-Augmented Generation) module for KnowledgeOS.

Provides document loading, chunking, embedding, vector storage,
and retrieval capabilities for knowledge-based AI systems.

Components:
- DocumentLoader: Load documents from various formats
- TextSplitter: Split documents into chunks
- EmbeddingManager: Create embeddings using Gemini
- VectorStoreManager: Manage FAISS vector store
- KnowledgeRetriever: Retrieve relevant documents
- RAGPipeline: Orchestrate the complete RAG workflow
"""

from rag.loaders import DocumentLoader
from rag.splitter import TextSplitter
from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStoreManager
from rag.retriever import KnowledgeRetriever
from rag.pipeline import RAGPipeline

__all__ = [
    "DocumentLoader",
    "TextSplitter",
    "EmbeddingManager",
    "VectorStoreManager",
    "KnowledgeRetriever",
    "RAGPipeline",
]
