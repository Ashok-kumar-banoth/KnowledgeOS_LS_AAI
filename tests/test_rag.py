"""
Tests for RAG module.

Tests document loading, text splitting, embeddings, vector store, retrieval,
and complete pipeline functionality.

All tests use mocking to avoid external API calls.
"""

import pytest
from unittest.mock import Mock, patch, MagicMock
from pathlib import Path
from langchain_core.documents import Document

from rag.loaders import DocumentLoader
from rag.splitter import TextSplitter
from rag.embeddings import EmbeddingManager
from rag.vector_store import VectorStoreManager
from rag.retriever import KnowledgeRetriever
from rag.pipeline import RAGPipeline
from config.settings import settings


class TestDocumentLoader:
    """Test document loading functionality."""
    
    def test_loader_initialization(self) -> None:
        """Test DocumentLoader initializes correctly."""
        loader = DocumentLoader()
        assert loader is not None
        assert loader.document_path is not None
    
    def test_loader_with_custom_path(self) -> None:
        """Test DocumentLoader with custom path."""
        loader = DocumentLoader("/custom/path")
        # Path object normalizes separators for the OS
        assert "/custom/path" in str(loader.document_path) or "\\custom\\path" in str(loader.document_path)
    
    def test_supported_extensions(self) -> None:
        """Test supported file extensions."""
        loader = DocumentLoader()
        assert ".pdf" in loader.SUPPORTED_EXTENSIONS
        assert ".txt" in loader.SUPPORTED_EXTENSIONS
    
    @patch("rag.loaders.PyPDFLoader")
    def test_load_single_pdf_file(self, mock_pdf_loader) -> None:
        """Test loading a single PDF file."""
        # Mock PDF loader
        mock_loader = MagicMock()
        mock_loader.load.return_value = [
            Document(page_content="Test content", metadata={})
        ]
        mock_pdf_loader.return_value = mock_loader
        
        loader = DocumentLoader()
        
        # Test loading
        with patch.object(Path, "suffix", ".pdf"):
            with patch.object(Path, "is_file", return_value=True):
                # Would require proper mocking of file system
                pass
    
    def test_load_documents_empty_directory(self) -> None:
        """Test loading from empty directory."""
        with patch.object(Path, "exists", return_value=True):
            with patch.object(Path, "is_dir", return_value=True):
                with patch.object(Path, "glob", return_value=[]):
                    loader = DocumentLoader()
                    # This should handle empty directory gracefully
                    assert loader is not None


class TestTextSplitter:
    """Test text splitting functionality."""
    
    def test_splitter_initialization(self) -> None:
        """Test TextSplitter initializes correctly."""
        splitter = TextSplitter()
        assert splitter is not None
        assert splitter.chunk_size == settings.chunk_size
        assert splitter.chunk_overlap == settings.chunk_overlap
    
    def test_splitter_with_custom_config(self) -> None:
        """Test TextSplitter with custom configuration."""
        splitter = TextSplitter(chunk_size=500, chunk_overlap=50)
        assert splitter.chunk_size == 500
        assert splitter.chunk_overlap == 50
    
    def test_splitter_invalid_overlap(self) -> None:
        """Test that overlap >= size raises error."""
        with pytest.raises(ValueError):
            TextSplitter(chunk_size=100, chunk_overlap=150)
    
    def test_split_empty_documents(self) -> None:
        """Test splitting empty document list."""
        splitter = TextSplitter()
        result = splitter.split_documents([])
        assert result == []
    
    def test_split_text_empty_string(self) -> None:
        """Test splitting empty text."""
        splitter = TextSplitter()
        result = splitter.split_text("")
        assert result == []
    
    def test_get_splitter_config(self) -> None:
        """Test getting splitter configuration."""
        splitter = TextSplitter(chunk_size=800, chunk_overlap=100)
        config = splitter.get_config()
        assert config["chunk_size"] == 800
        assert config["chunk_overlap"] == 100


class TestEmbeddingManager:
    """Test embedding manager functionality."""
    
    def test_embedding_manager_initialization_no_key(self) -> None:
        """Test EmbeddingManager initializes with the local backend configuration."""
        with patch.object(settings, "gemini_api_key", None):
            manager = EmbeddingManager()
            assert manager.api_key is None

    @patch("rag.embeddings.HuggingFaceEmbeddings")
    def test_embedding_manager_initialization_with_key(self, mock_embeddings) -> None:
        """Test EmbeddingManager uses the Hugging Face backend."""
        mock_embeddings.return_value.embed_query.return_value = [0.1, 0.2, 0.3]
        with patch.object(settings, "gemini_api_key", "test-key"):
            manager = EmbeddingManager()
            assert manager.api_key == "test-key"
            assert manager.model == settings.embedding_model
    
    def test_embedding_config(self) -> None:
        """Test embedding configuration."""
        with patch.object(settings, "gemini_api_key", None):
            manager = EmbeddingManager()
            config = manager.get_config()
            assert "initialized" in config
            assert "api_key_configured" in config
    
    def test_embed_text_empty_string(self) -> None:
        """Test embedding empty text raises error."""
        with patch.object(settings, "gemini_api_key", None):
            manager = EmbeddingManager()
            with pytest.raises(ValueError):
                manager.embed_text("")
    
    def test_embed_documents_empty_list(self) -> None:
        """Test embedding empty document list raises error."""
        with patch.object(settings, "gemini_api_key", None):
            manager = EmbeddingManager()
            with pytest.raises(ValueError):
                manager.embed_documents([])


class TestVectorStoreManager:
    """Test vector store management."""
    
    def test_vector_store_initialization(self) -> None:
        """Test VectorStoreManager initializes correctly."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            assert store is not None
            assert not store.is_initialized()
    
    def test_vector_store_not_initialized(self) -> None:
        """Test operations on uninitialized store."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            assert not store.is_initialized()

    def test_load_uses_dangerous_deserialization_for_local_faiss(self, tmp_path: Path) -> None:
        """Test persisted FAISS indexes are loaded with the required deserialization flag."""
        class DummyEmbeddings:
            def __init__(self):
                self.embeddings = object()

            def is_initialized(self) -> bool:
                return True

        embeddings = DummyEmbeddings()
        store = VectorStoreManager(embeddings=embeddings, db_path=str(tmp_path / "vectorstore"))
        store.db_path.mkdir(parents=True, exist_ok=True)

        with patch("rag.vector_store.FAISS.load_local", return_value=MagicMock()) as mock_load_local:
            result = store.load()

        assert result is True
        mock_load_local.assert_called_once_with(
            str(store.db_path),
            embeddings.embeddings,
            allow_dangerous_deserialization=True,
        )
    
    def test_vector_store_get_info(self) -> None:
        """Test getting vector store info."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            info = store.get_info()
            assert "initialized" in info
            assert "path" in info
            assert "path_exists" in info
    
    def test_create_empty_documents_error(self) -> None:
        """Test creating store with empty documents raises error."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            with pytest.raises(ValueError):
                store.create([])
    
    def test_add_documents_uninitialized(self) -> None:
        """Test adding to uninitialized store raises error."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            docs = [Document(page_content="test")]
            with pytest.raises(RuntimeError):
                store.add_documents(docs)


class TestKnowledgeRetriever:
    """Test knowledge retrieval."""
    
    def test_retriever_initialization(self) -> None:
        """Test KnowledgeRetriever initializes correctly."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            retriever = KnowledgeRetriever(vector_store=store)
            assert retriever is not None
    
    def test_retrieve_empty_query(self) -> None:
        """Test retrieve with empty query raises error."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            retriever = KnowledgeRetriever(vector_store=store)
            with pytest.raises(ValueError):
                retriever.retrieve("")
    
    def test_retrieve_uninitialized_store(self) -> None:
        """Test retrieve with uninitialized store raises error."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            retriever = KnowledgeRetriever(vector_store=store)
            with pytest.raises(RuntimeError):
                retriever.retrieve("test query")
    
    def test_format_empty_documents(self) -> None:
        """Test formatting empty document list."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            retriever = KnowledgeRetriever(vector_store=store)
            result = retriever.format_retrieved_context([])
            assert result == ""
    
    def test_retriever_stats(self) -> None:
        """Test retriever statistics."""
        with patch.object(settings, "gemini_api_key", None):
            embeddings = EmbeddingManager()
            store = VectorStoreManager(embeddings=embeddings)
            retriever = KnowledgeRetriever(vector_store=store)
            stats = retriever.get_stats()
            assert "vector_store_initialized" in stats


class TestRAGPipeline:
    """Test complete RAG pipeline."""
    
    def test_pipeline_initialization(self) -> None:
        """Test RAGPipeline initializes correctly."""
        with patch.object(settings, "gemini_api_key", None):
            pipeline = RAGPipeline()
            assert pipeline is not None
            assert pipeline.loader is not None
            assert pipeline.splitter is not None
            assert pipeline.embeddings is not None
            assert pipeline.vector_store is not None
            assert pipeline.retriever is not None
    
    def test_pipeline_with_custom_paths(self) -> None:
        """Test RAGPipeline with custom paths."""
        with patch.object(settings, "gemini_api_key", None):
            pipeline = RAGPipeline(
                document_path="/custom/docs",
                vector_db_path="/custom/db",
            )
            assert pipeline is not None
    
    def test_pipeline_get_status(self) -> None:
        """Test getting pipeline status."""
        with patch.object(settings, "gemini_api_key", None):
            pipeline = RAGPipeline()
            status = pipeline.get_status()
            assert "embeddings_initialized" in status
            assert "vector_store_initialized" in status
            assert "documents_loaded" in status
            assert "chunks_created" in status
    
    def test_pipeline_ingest_empty_documents(self) -> None:
        """Test ingesting empty documents."""
        with patch.object(settings, "gemini_api_key", None):
            pipeline = RAGPipeline()
            # Mock loader to return empty
            with patch.object(pipeline.loader, "load_documents", return_value=[]):
                count = pipeline.ingest_documents()
                assert count == 0
    
    def test_pipeline_retrieve_empty_query(self) -> None:
        """Test retrieval with empty query."""
        with patch.object(settings, "gemini_api_key", None):
            pipeline = RAGPipeline()
            with pytest.raises(ValueError):
                pipeline.retrieve_context("")
    
    def test_pipeline_reset(self) -> None:
        """Test pipeline reset."""
        with patch.object(settings, "gemini_api_key", None):
            pipeline = RAGPipeline()
            # Add some data
            pipeline.loaded_documents = [Document(page_content="test")]
            assert len(pipeline.loaded_documents) == 1
            
            # Reset
            pipeline.reset()
            assert len(pipeline.loaded_documents) == 0
            assert len(pipeline.chunks) == 0
    
    def test_pipeline_load_nonexistent_store(self) -> None:
        """Test loading nonexistent vector store."""
        with patch.object(settings, "gemini_api_key", None):
            with patch.object(
                VectorStoreManager,
                "load",
                side_effect=FileNotFoundError("Not found"),
            ):
                pipeline = RAGPipeline()
                result = pipeline.load_existing_store()
                assert result is False


class TestRAGConfiguration:
    """Test RAG configuration."""
    
    def test_rag_config_exists(self) -> None:
        """Test RAG configuration is present."""
        assert hasattr(settings, "vector_db_path")
        assert hasattr(settings, "document_path")
        assert hasattr(settings, "chunk_size")
        assert hasattr(settings, "chunk_overlap")
    
    def test_rag_config_defaults(self) -> None:
        """Test RAG configuration defaults."""
        assert settings.chunk_size > 0
        assert settings.chunk_overlap >= 0
        assert settings.chunk_overlap < settings.chunk_size


if __name__ == "__main__":
    pytest.main([__file__, "-v"])


def test_clean_clone_demo_creates_and_reloads_real_faiss(tmp_path):
    """Use the public sample and real FAISS, with no model download or credentials."""
    from langchain_core.embeddings import Embeddings

    class FixtureEmbeddings(Embeddings):
        def embed_documents(self, texts):
            return [self.embed_query(text) for text in texts]

        def embed_query(self, text):
            return [1.0, 0.0, 0.0]

    sample = Path(__file__).resolve().parents[1] / "examples" / "documents"
    index = tmp_path / "demo_index"
    with patch("rag.embeddings.HuggingFaceEmbeddings", return_value=FixtureEmbeddings()):
        pipeline = RAGPipeline(vector_db_path=str(index))
        assert pipeline.ingest_documents(str(sample)) == 1
        assert (index / "index.faiss").is_file()
        assert (index / "index.pkl").is_file()
        reloaded = RAGPipeline(vector_db_path=str(index))
        assert reloaded.load_existing_store()
        docs = reloaded.retrieve_documents("How do SQLite transactions work?")
        assert len(docs) == 1
        assert "SQLite transactions guarantee atomicity." in docs[0].page_content
