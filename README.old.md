# KnowledgeOS

Autonomous Multi-Agent AI Knowledge Platform

KnowledgeOS is a production-oriented AI platform for building autonomous knowledge workflows that can reason over documents, interact with tools, maintain memory, and deliver grounded responses. It combines multi-agent orchestration, retrieval-augmented generation, provider-flexible LLM access, and a deployable API layer into a single engineering-focused system.

## Overview

Modern organizations work with large volumes of unstructured knowledge spread across documents, tools, and internal systems. KnowledgeOS provides an autonomous AI system that can understand user queries, retrieve relevant information, reason through specialized agents, execute actions using tools, maintain memory, and evaluate response quality.

## Key Features

| Feature | Description |
|---|---|
| Multi-Agent System | Supervisor, Retrieval, Reasoning, Verification, and Action agents collaborate in a structured workflow. |
| RAG Pipeline | Documents are ingested, chunked, embedded, and retrieved to ground responses in relevant context. |
| LangGraph Orchestration | Workflow state, routing, and coordination are managed through a graph-based execution layer. |
| Memory System | Supports short-term conversational context and long-term persistent memory. |
| Tool Framework | Includes reusable tools for file, search, and database-style operations. |
| Evaluation Framework | Measures response quality, retrieval relevance, reliability, and agent execution outcomes. |
| Multi-provider LLM | Supports Google Gemini and Groq through a provider abstraction layer. |
| Production API | Exposes the platform through FastAPI REST endpoints for querying and monitoring. |
| Deployment | Includes Docker-based deployment support for local and containerized environments. |

## System Architecture

```mermaid
flowchart TD
    U[User] --> A[FastAPI Layer]
    A --> B[LangGraph Orchestrator]
    B --> C[Supervisor Agent]

    C --> D[Retrieval Agent]
    C --> E[Reasoning Agent]
    C --> F[Verification Agent]
    C --> G[Action Agent]

    D --> H[RAG Pipeline]
    E --> I[Memory System]
    F --> J[Evaluation Layer]
    G --> K[Tool Framework]

    H --> L[Files / Search / Database]
    K --> L
```

## Multi-Agent Workflow

### Supervisor Agent
Responsibilities include understanding the task, selecting the appropriate workflow path, and coordinating other agents.

### Retrieval Agent
Responsibilities include searching the knowledge base, retrieving relevant context, and grounding subsequent reasoning.

### Reasoning Agent
Responsibilities include analyzing retrieved context, synthesizing responses, and forming useful conclusions.

### Verification Agent
Responsibilities include validating outputs, checking for inconsistencies, and reducing hallucination risk.

### Action Agent
Responsibilities include executing external actions, invoking tools, and interacting with surrounding systems.

## RAG Architecture

```text
Documents
  -> Loader
  -> Text Chunking
  -> Local Sentence Transformer Embeddings
  -> Vector Database (FAISS)
  -> Retriever
  -> LLM Generation (Groq)
```

KnowledgeOS now uses local Hugging Face Sentence Transformers for embeddings so retrieval stays fully local, avoids vendor-specific embedding APIs, and keeps the FAISS-based retrieval path unchanged.

This design enables semantic search, vector-based retrieval, and grounded answers that are anchored in source material rather than relying solely on model memory.

## Multi-Provider LLM Architecture

```text
Application
  -> LLM Client
  -> Provider Layer
  -> Gemini Provider
  -> Groq Provider
```

The abstraction layer provides provider flexibility, reduces vendor lock-in, and makes it easier to optimize model selection by workload.

## Memory Architecture

Short-term memory preserves immediate conversational context, while long-term memory stores persistent information that can be recalled later.

```text
Agent -> Memory Manager -> Storage
```

## Evaluation Framework

KnowledgeOS includes a dedicated evaluation layer that measures reliability and quality across the system.

### Response Quality
- relevance
- completeness
- clarity

### Retrieval Quality
- context relevance
- source grounding

### Reliability
- hallucination risk
- consistency

### Agent Performance
- execution success
- routing success
- decision quality

## API Usage

KnowledgeOS exposes a FastAPI-based interface for querying and monitoring the system.

### Endpoints
- POST /api/v1/query
- GET /api/v1/health
- GET /api/v1/status
- GET /api/v1/metrics

Example request:

```json
{
  "query": "Summarize the latest project documentation",
  "conversation_id": "demo-session"
}
```

## Deployment

### Local

```bash
pip install -r requirements.txt
python main.py
```

### Docker

```bash
docker compose up
```

## Testing

KnowledgeOS includes comprehensive automated testing with a strong emphasis on reliability and regression protection.

Current status:
- 190+ tests passing
- unit tests
- integration tests
- mocked API tests

## Technology Stack

| Category | Technologies |
|---|---|
| Language | Python |
| AI Frameworks | LangChain, LangGraph |
| LLMs | Gemini, Groq |
| Retrieval | Hugging Face embeddings, FAISS |
| Backend | FastAPI |
| Database | SQLite |
| Deployment | Docker |
| Testing | Pytest |

## Project Highlights

- Designed a scalable multi-agent architecture using LangGraph
- Built a production-style RAG pipeline for grounded retrieval
- Implemented a tool-calling framework for agent actions
- Added an evaluation system for response quality and reliability
- Created a provider-independent LLM layer for model flexibility
- Exposed the workflow through a REST API for real-world use

# Development Workflow & Testing Guide

## Development Workflow

A recommended development workflow for KnowledgeOS is:

1. Activate the Python environment
2. Make targeted code changes
3. Run automated tests
4. Verify LLM configuration
5. Test the API locally
6. Commit changes with a clear message

## Step 1: Run Automated Tests

KnowledgeOS includes a comprehensive automated test suite covering:

- LLM layer
- RAG pipeline
- Agents
- LangGraph workflows
- Memory system
- Tool framework
- Evaluation framework
- API layer

Run the full suite with:

```bash
py -m pytest -q
```

## Future Improvements

Planned enhancements include:
- MCP server integration
- cloud deployment
- authentication and access control
- frontend dashboard
- streaming responses
