# KnowledgeOS

<p align="center">
  <img src="https://img.shields.io/badge/Version-v1.0.0-blue" alt="Version" />
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB" alt="Python" />
  <img src="https://img.shields.io/badge/FastAPI-0.110%2B-009688" alt="FastAPI" />
  <img src="https://img.shields.io/badge/LangGraph-Multi-Agent-6A5ACD" alt="LangGraph" />
  <img src="https://img.shields.io/badge/LangChain-RAG-1C3C5C" alt="LangChain" />
  <img src="https://img.shields.io/badge/FAISS-Vector%20Search-4CAF50" alt="FAISS" />
  <img src="https://img.shields.io/badge/Docker-Ready-2496ED" alt="Docker" />
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License" />
  <img src="https://img.shields.io/badge/Tests-193%20Passed%20%2B%201%20Skipped-success" alt="Tests" />
</p>

<p align="center">
  <strong>Production-Ready Multi-Agent AI Knowledge Platform</strong>
</p>

<p align="center">
  Enterprise-grade Retrieval-Augmented Generation (RAG) platform powered by LangGraph, FastAPI, FAISS, memory, and multi-agent orchestration.
</p>

---

## Table of Contents

- [Why KnowledgeOS?](#why-knowledgeos)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [System Architecture](#system-architecture)
- [Project Highlights](#project-highlights)

---

## Why KnowledgeOS?

Traditional chatbots often fail because they rely on static prompts and shallow context. KnowledgeOS is built for situations where accuracy, grounding, and reliability matter.

- Why traditional chatbots fail: they often hallucinate, lack domain context, and cannot reliably reason over private or evolving knowledge.
- Why multi-agent systems help: specialized agents can divide retrieval, reasoning, verification, and action into clearer, more resilient steps.
- Why RAG is important: retrieval-augmented generation connects answers to real evidence instead of relying solely on model memory.
- Why memory matters: persistent context helps the system retain prior interactions and improve continuity across sessions.
- Why evaluation matters: quality scoring and evaluation loops make the system more trustworthy for production environments.

---

## Key Features

### 🧠 AI

- Multi-agent orchestration for retrieval, reasoning, verification, and action execution
- LangGraph-powered workflow orchestration with deterministic execution paths
- LLM-agnostic reasoning support for modern conversational AI use cases
- Context-aware response generation grounded in retrieved documents

### ⚡ Performance

- FastAPI-based REST API for low-latency serving and integration
- Efficient vector search through FAISS for semantic retrieval
- Optimized retrieval pipeline for document-grounded answer generation
- Lightweight modular services designed for maintainability and extensibility

### 📚 Knowledge

- Retrieval-Augmented Generation (RAG) over private knowledge bases
- Semantic document retrieval with support for persisted vector stores
- Context enrichment from retrieved sources before final answer generation
- Structured handling of knowledge sources for grounded responses

### 🛠 Engineering

- Modular project structure with clearly separated API, agents, graph, memory, and RAG layers
- Docker-ready deployment workflow for consistent environments
- Configurable settings and environment-driven integrations
- Clean separation between orchestration, retrieval, and evaluation logic

### 📊 Evaluation

- Built-in evaluation framework for response quality and retrieval reliability
- Confidence-aware scoring and agent performance tracking
- Quality monitoring suitable for production review and iteration
- Structured metadata for observability and debugging

---

## Technology Stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Orchestration | LangGraph | Multi-step agent workflow orchestration |
| LLM Integration | LangChain | Prompting and tool-augmented reasoning workflows |
| API Layer | FastAPI | High-performance REST API |
| Vector Search | FAISS | Semantic similarity search over documents |
| Embeddings | Sentence Transformers | Local and efficient text embeddings |
| LLM Providers | Gemini, Groq | Generation and reasoning backends |
| Runtime | Python | Core application logic and service layer |
| Containerization | Docker | Reproducible deployment environment |
| Testing | Pytest | Automated regression and integration testing |
| Storage | SQLite | Lightweight persistence for memory and state |

---

## System Architecture

KnowledgeOS is organized as a layered, production-ready architecture that separates user interaction, orchestration, knowledge retrieval, memory, evaluation, and response generation.

```mermaid
flowchart TD
    U["User"] --> API["FastAPI REST API"]
    API --> KS["Knowledge Service"]
    KS --> LG["LangGraph Orchestrator"]

    LG --> SA["Supervisor Agent"]
    LG --> RA["Retrieval Agent"]
    LG --> RY["Reasoning Agent"]
    LG --> VA["Verification Agent"]
    LG --> AA["Action Agent"]

    RA --> RAG["RAG Pipeline"]
    RAG --> EMB["Embeddings"]
    EMB --> FAISS["FAISS Vector Store"]
    FAISS --> DOCS["Documents"]

    SA --> EV["Evaluation Layer"]
    RA --> EV
    RY --> EV
    VA --> EV
    AA --> EV

    MM["Memory Manager"] --> SA
    MM --> RA
    MM --> RY
    MM --> VA
    MM --> AA

    EV --> RG["Response Generator"]
    RG --> U
```

> This layered design keeps the system modular, auditable, and easier to evolve as new agents, retrievers, or evaluation strategies are introduced.

---

## Multi-Agent Workflow

KnowledgeOS uses a staged multi-agent workflow so each responsibility is handled by a dedicated agent rather than a monolithic prompt.

```mermaid
flowchart LR
    subgraph Input["Input"]
        Q["User Query"]
    end

    subgraph Agents["Agents"]
        S["Supervisor"]
        R["Retrieval"]
        Y["Reasoning"]
        V["Verification"]
        A["Action"]
    end

    subgraph Output["Output"]
        E["Evaluation"]
        F["Final Response"]
    end

    Q --> S --> R --> Y --> V --> A --> E --> F
```

Each step is intentionally sequential and observable, which improves reliability and makes debugging much easier during production development.

---

## Retrieval-Augmented Generation (RAG)

The retrieval layer grounds the model in documents instead of relying purely on model memory.

```mermaid
flowchart TD
    PDFs["PDFs"] --> Loader["Document Loader"]
    Loader --> Splitter["Text Splitter"]
    Splitter --> Embedding["Embedding Model"]
    Embedding --> FAISSDB["FAISS"]
    FAISSDB --> Retriever["Retriever"]
    Retriever --> Context["Retrieved Context"]
    Context --> LLM["LLM"]
    LLM --> Response["Grounded Response"]
```

This pipeline is designed to support knowledge-heavy use cases where factual grounding and source traceability are essential.

---

## Memory System

KnowledgeOS includes a structured memory layer so agents can retain context and improve continuity across interactions.

```mermaid
flowchart TD
    C["Conversation"] --> MM["Memory Manager"]
    MM --> SQL["SQLite Storage"]
    SQL --> CI["Context Injection"]
    CI --> AGENTS["Agents"]
    AGENTS --> FR["Final Response"]
```

The memory layer complements retrieval by providing conversation continuity while the RAG layer supplies grounded external context.

---

## API Request Lifecycle

Every incoming user request follows a consistent lifecycle from API ingestion through evaluation and response generation.

```mermaid
flowchart TD
    Client["Client"] --> Query["POST /api/v1/query"]
    Query --> FastAPI["FastAPI"]
    FastAPI --> Service["Knowledge Service"]
    Service --> Graph["LangGraph"]
    Graph --> Agents["Agents"]
    Agents --> Eval["Evaluation"]
    Eval --> JSON["JSON Response"]
```

This lifecycle makes the application easy to reason about, test, and extend as new capabilities are added.

---

## Project Structure

The repository is organized into clear layers so each subsystem can evolve independently without disrupting the rest of the platform.

```text
KnowledgeOS/
├── api/                  # REST endpoints, schemas, and dependency wiring
├── agents/               # Supervisor, retrieval, reasoning, verification, and action agents
├── config/               # Environment-driven configuration and settings
├── data/                 # Local persistence folders and vector store assets
├── docs/                 # Documentation and design assets
├── evaluation/           # Evaluation logic and quality-scoring framework
├── graph/                # LangGraph nodes, edges, state, and workflow definitions
├── llm/                  # LLM client abstractions and provider integrations
├── memory/               # Memory management and storage integration
├── rag/                  # Document loading, splitting, embeddings, retrieval, and FAISS logic
├── services/             # Core service layer orchestrating the knowledge system
├── tests/                # Regression, API, workflow, and RAG test coverage
├── .env.example          # Example environment configuration
├── Dockerfile            # Container build definition
├── requirements.txt      # Python dependency manifest
└── README.md             # Project landing page and documentation
```

> A clean project structure is essential for maintainability, especially in multi-agent systems where responsibilities are intentionally distributed across several layers.

---

## Project Highlights

- Production-ready multi-agent AI knowledge platform
- Grounded retrieval pipeline with FAISS-based semantic search
- Reliable API layer for real-world application integration
- Modular architecture suitable for enterprise extension
- Evaluation and quality monitoring built into the system
- Designed for research, prototyping, and production deployment workflows

---

# 📸 Project Demo

## 🚀 Swagger API

![Swagger UI](assets/swagger-ui.png)

---

## 💬 Query Example

![API Response](assets/api-response.png)

---

## 📁 Project Structure

![Project Structure](assets/project-structure.png)

---

## ✅ Automated Test Suite

![Tests](assets/tests.png)