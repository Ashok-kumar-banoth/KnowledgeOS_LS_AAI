"""Retrieval agent that reuses the existing RAG retriever."""

from typing import Any, Optional

from agents.base_agent import BaseAgent
from rag.retriever import KnowledgeRetriever
from rag.vector_store import VectorStoreManager
from utils.logger import logger


class RetrievalAgent(BaseAgent):
    """Agent responsible for retrieving relevant context documents."""

    def __init__(
        self,
        vector_store: Optional[VectorStoreManager] = None,
        retrieval_k: int = 4,
    ):
        super().__init__(name="retrieval_agent")
        self.vector_store = vector_store
        self.retrieval_k = retrieval_k
        self.retriever: Optional[KnowledgeRetriever] = None

    def initialize(self) -> bool:
        super().initialize()
        if self.vector_store is not None:
            self.retriever = KnowledgeRetriever(vector_store=self.vector_store)
            logger.info("RetrievalAgent: retriever initialized")
        else:
            logger.warning("RetrievalAgent: no vector store provided")
        return True

    def run(self, query: str) -> dict[str, Any]:
        """Retrieve relevant documents and return context payload."""
        self.validate_input(query)

        if self.retriever is None:
            raise RuntimeError("RetrievalAgent retriever is not initialized")

        logger.info("RetrievalAgent: retrieving documents")
        documents = self.retriever.retrieve(query, k=self.retrieval_k)
        sources = [doc.metadata.get("source_file", "Unknown") for doc in documents]

        return {
            "documents": documents,
            "sources": list(dict.fromkeys(sources)),
            "context": self.retriever.format_retrieved_context(documents),
            "count": len(documents),
        }
