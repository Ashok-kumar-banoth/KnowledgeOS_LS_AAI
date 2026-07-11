"""
API endpoint tests for KnowledgeOS.

Uses FastAPI TestClient with mocked dependencies.
"""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock, AsyncMock, patch
from datetime import datetime

from api.main import app
from api.dependencies import app_state
from services.knowledge_service import KnowledgeService


@pytest.fixture
def client():
    """FastAPI test client."""
    return TestClient(app)


@pytest.fixture
def mock_knowledge_service():
    """Mock knowledge service."""
    service = Mock(spec=KnowledgeService)
    service.initialized = True
    
    # Mock async process_query
    async def mock_process_query(query: str, conversation_id: str = None):
        return {
            "answer": f"Response to: {query}",
            "sources": [
                {
                    "title": "Test Document",
                    "page": 1,
                    "score": 0.85,
                    "snippet": "Test content about the query",
                    "relevance": 0.85,
                }
            ],
            "quality_score": 0.82,
            "execution_time": 0.45,
            "conversation_id": conversation_id or "test-conv",
            "metadata": {
                "error": None,
                "agent_metrics": {"success": True},
                "evaluation_result": {"id": "test-id"},
            },
        }
    
    service.process_query = mock_process_query
    return service


@pytest.fixture
def mock_evaluator():
    """Mock evaluation manager."""
    evaluator = Mock()
    evaluator.get_statistics.return_value = {
        "count": 10,
        "avg_overall": 0.78,
        "avg_response": 0.80,
        "avg_retrieval": 0.75,
        "avg_hallucination": 0.15,
        "avg_agent": 0.85,
        "min_overall": 0.60,
        "max_overall": 0.95,
    }
    return evaluator


@pytest.fixture
def initialized_app_state(mock_knowledge_service, mock_evaluator):
    """Initialize app state with mocks."""
    app_state.knowledge_service = mock_knowledge_service
    app_state.evaluator = mock_evaluator
    yield app_state
    # Cleanup
    app_state.knowledge_service = None
    app_state.evaluator = None
    app_state.request_count = 0
    app_state.total_execution_time = 0.0


class TestHealthEndpoint:
    """Test /health endpoint."""
    
    def test_health_endpoint_success(self, client, initialized_app_state):
        """Test health endpoint returns healthy status."""
        response = client.get("/api/v1/health")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] in ["healthy", "degraded"]
        assert "version" in data
        assert "services" in data
        assert "timestamp" in data
    
    def test_health_endpoint_uninitialized(self, client):
        """Test health endpoint when service not initialized."""
        # Reset app state
        app_state.knowledge_service = None
        
        response = client.get("/api/v1/health")
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "degraded"


class TestQueryEndpoint:
    """Test /query endpoint."""
    
    def test_query_endpoint_success(self, client, initialized_app_state):
        """Test successful query processing."""
        request_data = {
            "query": "What is machine learning?",
            "conversation_id": "test-conv-1",
            "include_sources": True,
        }
        
        response = client.post("/api/v1/query", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert "answer" in data
        assert "sources" in data
        assert "quality_score" in data
        assert "execution_time" in data
        assert "conversation_id" in data
        assert "metadata" in data
        
        assert isinstance(data["quality_score"], float)
        assert 0.0 <= data["quality_score"] <= 1.0
        assert data["execution_time"] >= 0.0
    
    def test_query_endpoint_with_sources(self, client, initialized_app_state):
        """Test query with sources included."""
        request_data = {
            "query": "What is RAG?",
            "include_sources": True,
        }
        
        response = client.post("/api/v1/query", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert len(data["sources"]) > 0
        assert data["sources"][0]["title"] == "Test Document"
        assert data["sources"][0]["page"] == 1
        assert data["sources"][0]["score"] == 0.85
        assert "snippet" in data["sources"][0]
    
    def test_query_endpoint_without_sources(self, client, initialized_app_state):
        """Test query without sources."""
        request_data = {
            "query": "What is Python?",
            "include_sources": False,
        }
        
        response = client.post("/api/v1/query", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["sources"] == []
    
    def test_query_endpoint_maps_legacy_relevance_to_score(self, client, initialized_app_state):
        """Test legacy relevance metadata is still mapped to the new score field."""
        app_state.knowledge_service.process_query = AsyncMock(
            return_value={
                "answer": "Response",
                "sources": [
                    {
                        "title": "Legacy Document",
                        "content": "Legacy snippet content",
                        "relevance": 0.77,
                    }
                ],
                "quality_score": 0.82,
                "execution_time": 0.45,
                "conversation_id": "legacy",
                "metadata": {},
            }
        )

        response = client.post(
            "/api/v1/query",
            json={"query": "Legacy query", "include_sources": True},
        )

        assert response.status_code == 200
        data = response.json()
        assert data["sources"][0]["score"] == 0.77
        assert data["sources"][0]["title"] == "Legacy Document"

    def test_query_endpoint_empty_query(self, client, initialized_app_state):
        """Test query endpoint with empty query."""
        request_data = {
            "query": "",
            "conversation_id": "test-conv",
        }
        
        response = client.post("/api/v1/query", json=request_data)
        
        assert response.status_code == 422  # Validation error
    
    def test_query_endpoint_service_not_ready(self, client):
        """Test query endpoint when service not initialized."""
        app_state.knowledge_service = None
        
        request_data = {"query": "Test query"}
        response = client.post("/api/v1/query", json=request_data)
        
        assert response.status_code == 503  # Service unavailable
    
    def test_query_endpoint_conversation_id_generation(self, client, initialized_app_state):
        """Test query generates conversation ID if not provided."""
        request_data = {
            "query": "Test query",
            # No conversation_id provided
        }
        
        response = client.post("/api/v1/query", json=request_data)
        
        assert response.status_code == 200
        data = response.json()
        
        assert "conversation_id" in data
        assert len(data["conversation_id"]) > 0


class TestMetricsEndpoint:
    """Test /metrics endpoint."""
    
    def test_metrics_endpoint_success(self, client, initialized_app_state):
        """Test metrics endpoint returns statistics."""
        response = client.get("/api/v1/metrics")
        
        assert response.status_code == 200
        data = response.json()
        
        assert "evaluation_metrics" in data
        assert "query_count" in data
        assert "timestamp" in data
        
        metrics = data["evaluation_metrics"]
        assert "total_evaluations" in metrics
        assert "avg_quality_score" in metrics
        assert "avg_response_score" in metrics
        assert "avg_retrieval_score" in metrics
    
    def test_metrics_endpoint_score_ranges(self, client, initialized_app_state):
        """Test that metrics are in valid ranges."""
        response = client.get("/api/v1/metrics")
        
        assert response.status_code == 200
        data = response.json()
        
        metrics = data["evaluation_metrics"]
        
        # Check score ranges
        assert 0.0 <= metrics["avg_quality_score"] <= 1.0
        assert 0.0 <= metrics["avg_response_score"] <= 1.0
        assert 0.0 <= metrics["avg_retrieval_score"] <= 1.0
        assert 0.0 <= metrics["avg_hallucination_risk"] <= 1.0
        assert 0.0 <= metrics["avg_agent_score"] <= 1.0
        assert 0.0 <= metrics["min_quality"] <= 1.0
        assert 0.0 <= metrics["max_quality"] <= 1.0
    
    def test_metrics_endpoint_evaluator_not_ready(self, client):
        """Test metrics endpoint when evaluator not initialized."""
        app_state.evaluator = None
        
        response = client.get("/api/v1/metrics")
        
        assert response.status_code == 503  # Service unavailable


class TestStatusEndpoint:
    """Test /status endpoint."""
    
    def test_status_endpoint_success(self, client, initialized_app_state):
        """Test status endpoint."""
        response = client.get("/api/v1/status")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["status"] == "running"
        assert "version" in data
        assert "requests_processed" in data
        assert "total_execution_time" in data
        assert "average_request_time" in data
        assert "timestamp" in data


class TestRootEndpoint:
    """Test root endpoint."""
    
    def test_root_endpoint(self, client):
        """Test root endpoint returns API information."""
        response = client.get("/")
        
        assert response.status_code == 200
        data = response.json()
        
        assert data["name"] == "KnowledgeOS API"
        assert "version" in data
        assert "docs" in data
        assert "health" in data


class TestAPIValidation:
    """Test API request validation."""
    
    def test_query_request_validation_missing_query(self, client, initialized_app_state):
        """Test validation with missing required field."""
        response = client.post("/api/v1/query", json={"conversation_id": "test"})
        
        assert response.status_code == 422  # Validation error
    
    def test_query_request_validation_too_long(self, client, initialized_app_state):
        """Test validation with query too long."""
        long_query = "a" * 10000  # Exceeds 5000 char limit
        response = client.post("/api/v1/query", json={"query": long_query})
        
        assert response.status_code == 422  # Validation error


class TestAPIIntegration:
    """Integration tests for API flow."""
    
    def test_full_query_flow(self, client, initialized_app_state):
        """Test complete query flow through API."""
        # First query
        response1 = client.post(
            "/api/v1/query",
            json={
                "query": "What is machine learning?",
                "conversation_id": "conv-123",
            }
        )
        
        assert response1.status_code == 200
        data1 = response1.json()
        conv_id = data1["conversation_id"]
        
        # Second query with same conversation
        response2 = client.post(
            "/api/v1/query",
            json={
                "query": "Tell me more about neural networks",
                "conversation_id": conv_id,
            }
        )
        
        assert response2.status_code == 200
        data2 = response2.json()
        assert data2["conversation_id"] == conv_id
    
    def test_metrics_after_queries(self, client, initialized_app_state):
        """Test metrics endpoint after processing queries."""
        # Process a query
        client.post(
            "/api/v1/query",
            json={"query": "Test query"}
        )
        
        # Check metrics
        response = client.get("/api/v1/metrics")
        
        assert response.status_code == 200
        data = response.json()
        assert data["query_count"] >= 1


class TestErrorHandling:
    """Test error handling in API."""
    
    def test_500_error_handling(self, client, initialized_app_state, mock_knowledge_service):
        """Test 500 error handling."""
        # Make the mock service raise an exception
        async def failing_process_query(*args, **kwargs):
            raise Exception("Service error")
        
        mock_knowledge_service.process_query = failing_process_query
        
        response = client.post(
            "/api/v1/query",
            json={"query": "Test"}
        )
        
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
