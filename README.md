# KnowledgeOS

KnowledgeOS is a production-ready multi-agent AI knowledge assistant built with LangGraph, FastAPI, Retrieval-Augmented Generation (RAG), FAISS, memory orchestration, evaluation tooling, Gemini/Groq LLM support, and Docker. It is designed to provide reliable, modular, and extensible knowledge workflows for enterprise-style AI applications.

## Badges

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688)
![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-6A5ACD)
![Gemini](https://img.shields.io/badge/Gemini-LLM-8A2BE2)
![Groq](https://img.shields.io/badge/Groq-LLM-FF6B6B)
![FAISS](https://img.shields.io/badge/FAISS-Vector%20Search-4CAF50)
![Docker](https://img.shields.io/badge/Docker-Ready-2496ED)
![MIT License](https://img.shields.io/badge/License-MIT-green)

## Features

- Multi-Agent Architecture with specialized agents for retrieval, reasoning, verification, and action execution
- LangGraph-based workflow orchestration for deterministic agent sequencing
- Retrieval-Augmented Generation (RAG) for grounded knowledge responses
- FAISS vector database support for fast semantic retrieval
- Long-term and short-term memory integration for context-aware interactions
- Multi-LLM support using Gemini and Groq
- Evaluation and reliability framework for scoring response quality and confidence
- FastAPI REST API for seamless integration into applications
- Docker deployment support for consistent environments
- Automated testing with Pytest
- Modular and extensible codebase for future enhancements

## System Architecture

The architecture diagram will be added here:

![Architecture Diagram](docs/architecture.png)

> Placeholder for the project architecture diagram.

## Workflow

The KnowledgeOS workflow follows a structured multi-step pipeline:

User Query

↓

FastAPI

↓

Supervisor Agent

↓

Retrieval Agent

↓

Vector Store (FAISS)

↓

Reasoning Agent

↓

Verification Agent

↓

Action Agent

↓

Aggregator

↓

Evaluation

↓

Final Response

## Project Structure

```text
KnowledgeOS/
├── api/
│   ├── dependencies.py
│   ├── main.py
│   ├── routes.py
│   └── schemas.py
├── agents/
│   ├── action_agent.py
│   ├── base_agent.py
│   ├── knowledge_agent.py
│   ├── reasoning_agent.py
│   ├── retrieval_agent.py
│   ├── supervisor_agent.py
│   └── verification_agent.py
├── config/
│   └── settings.py
├── data/
│   └── vectorstore/
├── docs/
├── evaluation/
│   └── agent_evaluator.py
├── graph/
│   ├── edges.py
│   ├── nodes.py
│   ├── state.py
│   └── workflow.py
├── llm/
│   └── client.py
├── memory/
│   └── storage.py
├── rag/
│   ├── embeddings.py
│   ├── loaders.py
│   ├── pipeline.py
│   ├── retriever.py
│   ├── splitter.py
│   └── vector_store.py
├── services/
│   └── knowledge_service.py
├── tests/
│   ├── test_api.py
│   ├── test_multi_agent.py
│   ├── test_rag.py
│   └── test_knowledge_service.py
├── .env.example
├── Dockerfile
├── requirements.txt
└── README.md
```

## Installation

Clone the repository and set up the environment:

```bash
git clone https://github.com/your-username/KnowledgeOS.git
cd KnowledgeOS
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Copy the environment template and configure your API keys:

```bash
copy .env.example .env
```

Then update the `.env` file with your Gemini and Groq credentials.

## Running the Project

Start the FastAPI server:

```bash
py -m uvicorn api.main:app --reload
```

Open the Swagger UI:

```text
http://127.0.0.1:8000/docs
```

## Running Tests

Run the automated test suite:

```bash
py -m pytest -q
```

Current verification status:

- 192 Passed
- 1 Skipped

## API Endpoints

### POST /api/v1/query

Send a natural-language query to the KnowledgeOS workflow.

Example request:

```json
{
  "query": "Who issued the offer letter?",
  "include_sources": true
}
```

Example response:

```json
{
  "answer": "The offer letter was issued by the HR Team of Tutorlac.",
  "sources": [
    {
      "title": "Source",
      "content": "Offer letter content excerpt...",
      "relevance": 0.5
    }
  ],
  "quality_score": 0.71,
  "execution_time": 5.86,
  "conversation_id": "conv_1783748000"
}
```

### GET /api/v1/health

Returns the health status of the application.

### GET /api/v1/status

Returns runtime and execution statistics.

### GET /api/v1/metrics

Returns aggregated evaluation metrics and request counts.

## Technology Stack

| Layer | Technology |
| --- | --- |
| Language | Python |
| Workflow Engine | LangGraph |
| LLM Orchestration | LangChain |
| API | FastAPI |
| Vector Search | FAISS |
| Embeddings | Sentence Transformers |
| LLM Providers | Gemini, Groq |
| Containerization | Docker |
| Testing | Pytest |
| Storage | SQLite |

## Future Improvements

Planned enhancements include:

- Streaming responses for better user experience
- Multi-modal support for images and documents
- Web UI for interactive knowledge exploration
- Redis-based memory layer for distributed deployments
- Cloud deployment support for production environments
- Authentication and authorization for secure access

## Project Highlights

KnowledgeOS stands out through:

- Multi-agent orchestration for complex knowledge tasks
- Production-ready API layer
- 192+ automated tests for reliability
- Modular architecture for maintainability
- RAG pipeline for grounded responses
- Built-in evaluation framework for quality assurance
- Docker support for easy deployment

## License

This project is licensed under the MIT License.

## Acknowledgements

Special thanks to the following projects and communities:

- LangChain
- LangGraph
- Google Gemini
- Groq
- FastAPI
- FAISS
- Sentence Transformers
