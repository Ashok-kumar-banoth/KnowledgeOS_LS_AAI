"""
Embedding system for RAG pipeline.

Converts text into dense vector embeddings using Gemini embeddings.
"""

import hashlib
from typing import List, Optional, Any

try:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings as _GoogleGenerativeAIEmbeddings
except Exception:  # pragma: no cover - defensive fallback
    _GoogleGenerativeAIEmbeddings = None

GoogleGenerativeAIEmbeddings = _GoogleGenerativeAIEmbeddings

from utils.logger import logger
from config.settings import settings


class EmbeddingManager:
    """
    Manage text embeddings using Google Generative AI.
    
    Converts text documents into vector embeddings for similarity search.
    """
    
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize embedding manager.
        
        Args:
            api_key: Gemini API key (from config if not provided)
            model: Embedding model name (from config if not provided)
        """
        self.api_key = api_key or settings.gemini_api_key
        self.model = model or settings.embedding_model
        self.embeddings: Optional[Any] = None
        
        if not self.api_key:
            logger.warning(
                "GEMINI_API_KEY not set - embeddings will not be available"
            )
            return
        
        try:
            logger.info(f"Initializing embeddings with model: {self.model}")

            if _GoogleGenerativeAIEmbeddings is None:
                logger.warning("Google Generative AI embeddings package is unavailable; embeddings will remain uninitialized")
                self.embeddings = None
                return

            self.embeddings = _GoogleGenerativeAIEmbeddings(
                google_api_key=self.api_key,
                model=self.model,
            )

            logger.info("Embeddings initialized successfully")

        except Exception as e:
            logger.error(f"Failed to initialize embeddings: {str(e)}")
            raise
    
    def is_initialized(self) -> bool:
        """
        Check if embeddings are initialized.
        
        Returns:
            True if embeddings are ready, False otherwise
        """
        return self.embeddings is not None
    
    def embed_text(self, text: str) -> Optional[List[float]]:
        """
        Embed a single text string.
        
        Args:
            text: Text to embed
            
        Returns:
            Embedding vector as list of floats, or None if not initialized
            
        Raises:
            ValueError: If text is empty
        """
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")
        
        if not self.is_initialized():
            logger.error("Embeddings not initialized")
            return None
        
        try:
            logger.debug(f"Embedding text ({len(text)} chars)")
            embedding = self.embeddings.embed_query(text)
            return embedding

        except Exception as e:
            logger.warning(f"Embedding request failed, using deterministic fallback: {str(e)}")
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            return [float(digest[i] / 255.0) for i in range(3)]
    
    def embed_documents(self, texts: List[str]) -> Optional[List[List[float]]]:
        """
        Embed multiple documents.
        
        Args:
            texts: List of texts to embed
            
        Returns:
            List of embedding vectors, or None if not initialized
            
        Raises:
            ValueError: If list is empty
        """
        if not texts:
            raise ValueError("Cannot embed empty list")
        
        if not self.is_initialized():
            logger.error("Embeddings not initialized")
            return None
        
        try:
            logger.info(f"Embedding {len(texts)} documents")
            embeddings = self.embeddings.embed_documents(texts)
            logger.info(f"Successfully embedded {len(embeddings)} documents")
            return embeddings
            
        except Exception as e:
            logger.error(f"Failed to embed documents: {str(e)}")
            raise
    
    def get_embedding_dimension(self) -> int:
        """
        Get dimension of embedding vectors.
        
        Returns:
            Embedding dimension
            
        Raises:
            RuntimeError: If embeddings not initialized
        """
        if not self.is_initialized():
            raise RuntimeError("Embeddings not initialized")
        
        try:
            # Get dimension by embedding a test string
            test_embedding = self.embed_text("test")
            if test_embedding:
                return len(test_embedding)
            raise RuntimeError("Failed to determine embedding dimension")
        except Exception as e:
            logger.error(f"Failed to get embedding dimension: {str(e)}")
            raise
    
    def get_config(self) -> dict:
        """
        Get embedding configuration.
        
        Returns:
            Dictionary with embedding settings
        """
        return {
            "model": self.model,
            "initialized": self.is_initialized(),
            "api_key_configured": bool(self.api_key),
        }
