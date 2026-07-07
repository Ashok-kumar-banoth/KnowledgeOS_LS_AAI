"""
Document loading for RAG pipeline.

Handles loading documents from various sources (PDF, text, etc.)
and converting them to a standardized format.
"""

from pathlib import Path
from typing import List, Optional
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document

from utils.logger import logger
from config.settings import settings


class DocumentLoader:
    """
    Load documents from various file formats.
    
    Supports:
    - PDF files
    - Text files (.txt)
    - Directories (recursively)
    
    All documents are normalized to LangChain Document format.
    """
    
    SUPPORTED_EXTENSIONS = {".pdf", ".txt"}
    
    def __init__(self, document_path: Optional[str] = None):
        """
        Initialize document loader.
        
        Args:
            document_path: Path to documents (from config if not provided)
        """
        self.document_path = Path(document_path or settings.document_path)
        self.loaded_count = 0
        
        logger.info(f"Initialized DocumentLoader with path: {self.document_path}")
    
    def load_single_file(self, file_path: Path) -> List[Document]:
        """
        Load a single document file.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            List of Document objects
            
        Raises:
            ValueError: If file format not supported
        """
        file_path = Path(file_path)
        extension = file_path.suffix.lower()
        
        if extension not in self.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported file type: {extension}. "
                f"Supported: {self.SUPPORTED_EXTENSIONS}"
            )
        
        try:
            logger.info(f"Loading file: {file_path.name}")
            
            if extension == ".pdf":
                loader = PyPDFLoader(str(file_path))
            elif extension == ".txt":
                loader = TextLoader(str(file_path))
            else:
                raise ValueError(f"Unexpected extension: {extension}")
            
            documents = loader.load()
            
            # Add source metadata
            for doc in documents:
                doc.metadata["source_file"] = file_path.name
            
            logger.info(f"Loaded {len(documents)} pages from {file_path.name}")
            return documents
            
        except Exception as e:
            logger.error(f"Failed to load {file_path}: {str(e)}")
            raise
    
    def load_directory(self) -> List[Document]:
        """
        Load all supported documents from directory.
        
        Returns:
            List of all Document objects from directory
            
        Raises:
            FileNotFoundError: If document path doesn't exist
        """
        if not self.document_path.exists():
            logger.warning(f"Document path does not exist: {self.document_path}")
            return []
        
        if not self.document_path.is_dir():
            raise ValueError(f"Path is not a directory: {self.document_path}")
        
        all_documents = []
        file_count = 0
        
        logger.info(f"Scanning directory: {self.document_path}")
        
        # Find all supported files
        for extension in self.SUPPORTED_EXTENSIONS:
            for file_path in self.document_path.glob(f"*{extension}"):
                try:
                    documents = self.load_single_file(file_path)
                    all_documents.extend(documents)
                    file_count += 1
                except Exception as e:
                    logger.error(f"Skipping {file_path}: {str(e)}")
                    continue
        
        self.loaded_count = len(all_documents)
        logger.info(
            f"Loaded {self.loaded_count} documents from {file_count} files"
        )
        
        return all_documents
    
    def load_documents(self, path: Optional[str] = None) -> List[Document]:
        """
        Load documents from path or directory.
        
        Args:
            path: Optional specific file or directory path
            
        Returns:
            List of Document objects
            
        Example:
            >>> loader = DocumentLoader()
            >>> docs = loader.load_documents()
            >>> print(f"Loaded {len(docs)} documents")
        """
        if path:
            file_path = Path(path)
            if file_path.is_file():
                return self.load_single_file(file_path)
            elif file_path.is_dir():
                self.document_path = file_path
                return self.load_directory()
            else:
                raise FileNotFoundError(f"Path not found: {path}")
        
        return self.load_directory()
    
    def get_loaded_count(self) -> int:
        """
        Get count of documents loaded in last operation.
        
        Returns:
            Number of documents loaded
        """
        return self.loaded_count
