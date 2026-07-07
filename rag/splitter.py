"""
Text splitting for RAG pipeline.

Splits large documents into smaller chunks while preserving
metadata and context relationships.
"""

from typing import List, Optional
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from utils.logger import logger
from config.settings import settings


class TextSplitter:
    """
    Split documents into manageable chunks.
    
    Uses recursive character splitting to maintain semantic coherence.
    Configurable chunk size and overlap.
    """
    
    def __init__(
        self,
        chunk_size: Optional[int] = None,
        chunk_overlap: Optional[int] = None,
    ):
        """
        Initialize text splitter.
        
        Args:
            chunk_size: Size of each chunk in characters
            chunk_overlap: Overlap between chunks in characters
        """
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap
        
        # Validate configuration
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"Chunk overlap ({self.chunk_overlap}) must be less than "
                f"chunk size ({self.chunk_size})"
            )
        
        # Initialize LangChain splitter
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""],
        )
        
        logger.info(
            f"Initialized TextSplitter: size={self.chunk_size}, "
            f"overlap={self.chunk_overlap}"
        )
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        Split documents into chunks.
        
        Args:
            documents: List of Document objects to split
            
        Returns:
            List of Document objects with chunks
            
        Example:
            >>> splitter = TextSplitter()
            >>> chunks = splitter.split_documents(documents)
            >>> print(f"Created {len(chunks)} chunks")
        """
        if not documents:
            logger.warning("No documents provided for splitting")
            return []
        
        logger.info(f"Splitting {len(documents)} documents into chunks")
        
        try:
            # Split documents
            split_docs = self.splitter.split_documents(documents)
            
            logger.info(f"Created {len(split_docs)} chunks")
            
            # Add chunk metadata
            for i, doc in enumerate(split_docs):
                doc.metadata["chunk_id"] = i
                doc.metadata["chunk_size"] = len(doc.page_content)
            
            return split_docs
            
        except Exception as e:
            logger.error(f"Error splitting documents: {str(e)}")
            raise
    
    def split_text(self, text: str) -> List[str]:
        """
        Split a single text string into chunks.
        
        Args:
            text: Text string to split
            
        Returns:
            List of text chunks
            
        Example:
            >>> splitter = TextSplitter()
            >>> chunks = splitter.split_text(long_text)
        """
        if not text:
            logger.warning("Empty text provided for splitting")
            return []
        
        try:
            chunks = self.splitter.split_text(text)
            logger.debug(f"Split text into {len(chunks)} chunks")
            return chunks
        except Exception as e:
            logger.error(f"Error splitting text: {str(e)}")
            raise
    
    def get_config(self) -> dict:
        """
        Get current splitter configuration.
        
        Returns:
            Dictionary with splitter settings
        """
        return {
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "separators": self.splitter._separators,
        }
