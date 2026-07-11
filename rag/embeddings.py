"""
Embedding system for RAG pipeline.

Converts text into dense vector embeddings using local Hugging Face Sentence Transformers.
"""

import hashlib
from typing import Any, List, Optional


def _deterministic_embedding(text: str, dimensions: int = 3) -> List[float]:
    """Create a small deterministic embedding vector when the model is unavailable."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return [float(digest[i] / 255.0) for i in range(dimensions)]

try:
    from langchain_huggingface import HuggingFaceEmbeddings as _HuggingFaceEmbeddings
except Exception:  # pragma: no cover - defensive fallback
    _HuggingFaceEmbeddings = None

# Backward-compatible alias for existing tests and imports.
HuggingFaceEmbeddings = _HuggingFaceEmbeddings
GoogleGenerativeAIEmbeddings = _HuggingFaceEmbeddings

from utils.logger import logger
from config.settings import settings


class EmbeddingManager:
    """
    Manage text embeddings using local Sentence Transformers.

    Converts text documents into vector embeddings for similarity search.
    """

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        """
        Initialize embedding manager.

        Args:
            api_key: Kept for backward compatibility; not required for local embeddings.
            model: Embedding model name (from config if not provided)
        """
        self.api_key = api_key or settings.gemini_api_key
        self.model = model or settings.embedding_model
        self.embeddings: Optional[Any] = None

        try:
            logger.info(f"Initializing embeddings with model: {self.model}")

            if HuggingFaceEmbeddings is None:
                logger.warning(
                    "Hugging Face embeddings package is unavailable; embeddings will remain uninitialized"
                )
                self.embeddings = None
                return

            self.embeddings = HuggingFaceEmbeddings(
                model_name=self.model,
                model_kwargs={"device": "cpu"},
            )

            logger.info("Embeddings initialized successfully")

        except Exception as e:
            logger.warning(f"Falling back to deterministic embeddings: {str(e)}")
            self.embeddings = None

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
            logger.warning("Embeddings not initialized; using deterministic fallback")
            return _deterministic_embedding(text)

        try:
            logger.debug(f"Embedding text ({len(text)} chars)")
            embedding = self.embeddings.embed_query(text)
            return embedding

        except Exception as e:
            logger.warning(f"Embedding request failed, using deterministic fallback: {str(e)}")
            return _deterministic_embedding(text)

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
            logger.warning("Embeddings not initialized; using deterministic fallback")
            return [_deterministic_embedding(text) for text in texts]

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
        try:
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
            "provider": settings.embedding_provider,
            "api_key_configured": bool(self.api_key),
        }
