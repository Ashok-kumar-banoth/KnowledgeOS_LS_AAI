# KnowledgeOS - Historical development notes

This file documents earlier development phases; results and production aspirations below are historical, not current claims. See [README](README.md) for the verified local demo and limitations.

## Project Description

KnowledgeOS is a production-style multi-agent AI system designed to intelligently process, organize, and leverage knowledge through autonomous AI agents. The platform integrates advanced AI capabilities including LLM integration, retrieval-augmented generation (RAG), multi-agent orchestration, tool calling, memory management, and evaluation frameworks.

## Vision

Create a scalable, modular AI platform that demonstrates professional AI engineering practices suitable for production environments. The system will showcase:

- Clean, maintainable architecture
- Separation of concerns with modular design
- Enterprise-grade configuration management
- Comprehensive logging and monitoring
- Type-safe Python code with full type hints
- Proper testing and evaluation frameworks

## Current Development Phase

**Phase 10: Production Deployment + API Layer** ✓ COMPLETED

This phase transforms KnowledgeOS into a production-ready application with an API layer, service orchestration, Docker deployment, configuration management, and production-style error handling.

## Project Phases

| Phase | Status | Focus | Tests |
|-------|--------|-------|-------|
| Phase 1 | ✓ Complete | Foundation & Configuration | 5 |
| Phase 2 | ✓ Complete | LLM Intelligence Layer | 28 |
| Phase 3 | ✓ Complete | RAG Pipeline | 35 |
| **Phase 4** | **✓ Complete** | **Single Agent (KnowledgeAgent)** | **30** |
| **Phase 5** | **✓ Complete** | **LangGraph Workflow Engine** | **12** |
| **Phase 6** | **✓ Complete** | **Multi-Agent System** | **6** |
| **Phase 7** | **✓ Complete** | **Tool Calling + MCP-Ready Architecture** | **11** |
| **Phase 8** | **✓ Complete** | **Memory System** | **6** |
| **Phase 9** | **✓ Complete** | **Evaluation + Reliability** | **26** |
| **Phase 10** | **✓ Complete** | **Production Deployment + API Layer** | **18** |

**Total Tests Passing: 176/176** ✅

## Quick Start - Phase 9

```python
from memory import MemoryManager
from evaluation import EvaluationManager
from graph.workflow import KnowledgeGraph

# Set up components
from agents import (
  ActionAgent,
  ReasoningAgent,
  RetrievalAgent,
  SupervisorAgent,
  VerificationAgent,
)

supervisor = SupervisorAgent()
retrieval = RetrievalAgent(vector_store=vector_store)
reasoning = ReasoningAgent()
verification = VerificationAgent()
action = ActionAgent()
memory_manager = MemoryManager()
evaluator = EvaluationManager()  # NEW: Evaluation layer

for agent in (supervisor, retrieval, reasoning, verification, action):
  agent.set_memory_manager(memory_manager)
  agent.initialize()

knowledge_graph = KnowledgeGraph(
  supervisor_agent=supervisor,
  retrieval_agent=retrieval,
  reasoning_agent=reasoning,
  verification_agent=verification,
  action_agent=action,
)

# Execute workflow with automatic evaluation
result_state = knowledge_graph.run(
  "What is machine learning?",
  conversation_id="demo-session-1",
)

if result_state["error"]:
  print(f"Error: {result_state['error']}")
else:
  response = result_state["agent_response"]
  
  # NEW: Get evaluation results
  quality_score = result_state.get("quality_score", 0.5)
  eval_result = result_state.get("evaluation_result", {})
  
  print(f"Answer: {response.answer}")
  print(f"Sources: {response.sources}")
  print(f"Quality Score: {quality_score:.2f}")  # 0.0-1.0
  print(f"Hallucination Risk: {eval_result.get('metadata', {}).get('hallucination_risk', 'N/A'):.2f}")

# Generate evaluation report
evaluator.generate_report("./evaluation_report.json")

# Get statistics
stats = evaluator.get_statistics()
print(f"Average Quality: {stats['avg_overall']:.2f}")
print(f"Evaluations Run: {stats['count']}")
```

## Multi-Provider LLM Architecture

KnowledgeOS now supports multiple LLM providers while preserving the existing architecture.

Supported providers:
- Google Gemini
- Groq inference engine

Benefits:
- flexibility for different workloads
- performance optimization per provider
- reduced vendor dependency

Architecture flow:

Application
↓
LLM Client
↓
Provider Layer
↓
Gemini / Groq

The application continues to use the existing LLM abstraction entry point through the same client interface, so agents, workflow orchestration, memory, and API behavior remain unchanged.

## Project Architecture Overview

The final KnowledgeOS system will include these key components:

1. **Agents** - Specialized AI agents for different tasks
2. **Graph** - LangGraph-based workflow orchestration
3. **RAG Pipeline** - Retrieval-Augmented Generation system
4. **Tools** - Tool definitions and implementations for agent use
5. **Memory** - Conversation and long-term memory management
6. **Evaluation** - Output evaluation and quality assessment
7. **API** - REST API for external integration
8. **Frontend** - User interface (future phase)

## Folder Structure Explanation

```
KnowledgeOS/

├── agents/                    # AI agent implementations (Phase 2+)
├── graph/                     # LangGraph workflow definitions (Phase 2+)
├── rag/                       # RAG pipeline implementation (Phase 2+)
├── tools/                     # Tool definitions for agents (Phase 2+)
├── memory/                    # Memory management systems (Phase 2+)
├── evaluation/                # Evaluation and testing utilities (Phase 2+)
├── api/                       # REST API endpoints (Phase 2+)
├── frontend/                  # Frontend application (Phase 3+)
├── data/
│   ├── raw/                   # Raw input data
│   └── processed/             # Processed/transformed data
├── tests/                     # Test suite
├── config/
│   └── settings.py            # Configuration management
├── utils/
│   ├── logger.py              # Logging configuration
│   └── __init__.py
├── .env                       # Environment variables (DO NOT COMMIT)
├── .env.example               # Environment template
├── .gitignore                 # Git ignore rules
├── requirements.txt           # Python dependencies
├── README.md                  # This file
└── main.py                    # Application entry point
```

### Key Directories:

- **agents/** - Will contain specialized AI agents for different domains and tasks
- **graph/** - LangGraph state machines and workflow definitions
- **rag/** - Document processing, retrieval, and generation pipeline
- **tools/** - Tool implementations that agents can call
- **memory/** - Short-term conversation memory and long-term knowledge storage
- **evaluation/** - Metrics, evaluation functions, and test utilities
- **api/** - FastAPI endpoints and server configuration
- **data/** - Training data, documents, and processed information
- **tests/** - Unit tests, integration tests, and test utilities
- **config/** - Centralized configuration management
- **utils/** - Shared utilities and helpers

## Installation Instructions

### Prerequisites

- Python 3.11 or higher
- pip (Python package manager)
- Git

### Step 1: Clone the Repository

```bash
git clone <repository-url>
cd KnowledgeOS
```

### Step 2: Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Environment Setup

```bash
# Copy the example environment file
cp .env.example .env

# Edit .env with your actual values
# DO NOT commit .env to version control
```

## Environment Setup

The application uses environment variables for configuration. Create a `.env` file based on `.env.example`:

```
LLM_API_KEY=your_api_key_here
DATABASE_URL=your_database_url_here
VECTOR_DB_PATH=./data/vector_db
DEBUG=False
LOG_LEVEL=INFO
```

**Important**: The `.env` file is in `.gitignore` and should NEVER be committed to version control.

## Running the Project

### Start the Application

```bash
python main.py
```

Expected output:
```
==================================================
KnowledgeOS AI Platform Starting...
==================================================

INFO | utils.logger:get_logger:XX | Application: KnowledgeOS
INFO | utils.logger:get_logger:XX | Version: 0.1.0
INFO | utils.logger:get_logger:XX | Environment loaded successfully
...

==================================================
✓ Environment loaded successfully
✓ System ready
==================================================
```

### Run Tests

```bash
# Run all tests
pytest

# Run with coverage
pytest --cov=config tests/

# Run specific test file
pytest tests/test_config.py -v
```

### Code Quality Tools

```bash
# Format code
black .

# Sort imports
isort .

# Lint code
flake8 .

# Type checking
mypy .
```

## Current Phase Status

### Phase 1: Foundation ✓ Complete

- ✓ Project structure established
- ✓ Configuration management with Pydantic
- ✓ Logging system with loguru
- ✓ Application entry point
- ✓ Test framework setup
- ✓ Documentation foundation

### Phase 2: LLM Intelligence Layer ✓ Complete

- ✓ LLM client abstraction (Gemini integration)
- ✓ Configuration management for LLM settings
- ✓ Structured response schemas (Pydantic models)
- ✓ Prompt template management system
- ✓ Error handling and retry mechanism (tenacity)
- ✓ Comprehensive test coverage (mocked)
- ✓ Logging for all LLM operations

#### Phase 2: LLM Layer Architecture

The Phase 2 implementation provides a clean abstraction layer for LLM interactions:

**llm/client.py** - Core LLM client
- `LLMClient`: Main interface for LLM operations
- `generate()`: Simple text generation
- `generate_with_system_prompt()`: Generation with system instructions
- `generate_using_template()`: Use predefined prompt templates
- `generate_structured()`: Type-safe structured responses
- Automatic retry with exponential backoff (tenacity)
- Comprehensive error handling

**llm/schemas.py** - Type-safe response schemas
- `LLMRequest`: Input request definition
- `LLMResponse`: Standard response format
- `StructuredLLMResponse`: Base class for domain-specific responses
- `AnalysisResponse`: For analysis tasks
- `DecisionResponse`: For decision-making tasks
- `GenerationResponse`: For content generation tasks
- All schemas use Pydantic for validation

**llm/prompts/** - Centralized prompt management
- `base_prompts.py`: 6 foundational prompt templates
  - `GENERAL_ASSISTANT_PROMPT`: Default assistant behavior
  - `REASONING_PROMPT`: Structured reasoning tasks
  - `SUPERVISOR_PROMPT`: Multi-agent coordination
  - `EXTRACTION_PROMPT`: Information extraction
  - `EVALUATION_PROMPT`: Output evaluation
  - `SYNTHESIS_PROMPT`: Information synthesis
- `get_prompt()`: Retrieve prompt by name
- `list_available_prompts()`: Discover available templates

**Why Abstraction Matters:**

1. **Flexibility**: Easy to swap models (Gemini → OpenAI → Claude)
2. **Error Resilience**: Built-in retry logic with exponential backoff
3. **Maintainability**: Centralized configuration and prompts
4. **Type Safety**: Structured responses with Pydantic validation
5. **Testability**: Mockable for unit tests without API calls
6. **Logging**: Full tracing of LLM operations
7. **Scalability**: Ready for multi-agent coordination

**Example Usage:**

```python
from llm import get_llm_client, get_prompt
from llm.schemas import AnalysisResponse

# Get client
client = get_llm_client()

# Simple generation
response = client.generate("What is machine learning?")
print(response.content)

# With system prompt
response = client.generate_with_system_prompt(
    system="You are a Python expert.",
    user="Explain decorators in Python."
)

# Using prompt template
response = client.generate_using_template(
    "reasoning",
    "Is automation always beneficial?"
)

# Structured output (type-safe)
analysis = client.generate_structured(
    "Analyze the impact of AI",
    AnalysisResponse
)
print(f"Confidence: {analysis.confidence}")
```

**Configuration (from .env):**

```
GEMINI_API_KEY=your_api_key_here
LLM_MODEL=gemini-3.5-flash-lite
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=2048
LLM_MAX_RETRIES=3
```

### Phase 3: RAG Pipeline ✓ Complete

Phase 3 implements a complete Retrieval-Augmented Generation (RAG) foundation that enables KnowledgeOS to ingest documents, process them intelligently, create embeddings, store them in a vector database, and retrieve relevant information for downstream use.

#### Why RAG Matters for KnowledgeOS:

1. **Knowledge Grounding**: RAG grounds LLM responses in actual documents, reducing hallucinations
2. **Domain Knowledge**: Allows the system to leverage domain-specific documents and data
3. **Scalability**: Can process large document collections efficiently
4. **Currency**: Retrieved information reflects actual documents, not just training data
5. **Auditability**: Sources can be tracked and verified

#### Phase 3: RAG Pipeline Architecture

```mermaid
graph LR
    A["📄 Documents<br/>(PDF, TXT)"] --> B["📂 DocumentLoader<br/>(Load & Normalize)"]
    B --> C["✂️ TextSplitter<br/>(Chunk with Overlap)"]
    C --> D["🧮 EmbeddingManager<br/>(Gemini Embeddings)"]
    D --> E["🗃️ VectorStoreManager<br/>(FAISS Index)"]
    E --> F["💾 Vector DB<br/>(Persistent Storage)"]
    
    G["🔍 Query"] --> H["📊 KnowledgeRetriever<br/>(Similarity Search)"]
    F --> H
    H --> I["📋 Retrieved Context<br/>(Relevant Chunks)"]
    
    style A fill:#e1f5ff
    style B fill:#fff3e0
    style C fill:#f3e5f5
    style D fill:#e8f5e9
    style E fill:#fce4ec
    style F fill:#f1f8e9
    style G fill:#fffde7
    style H fill:#ffe0b2
    style I fill:#e0f2f1
```

#### RAG Module Components:

**rag/loaders.py** - Document ingestion
- `DocumentLoader`: Load documents from files and directories
- Supports PDF and TXT formats
- Preserves metadata (source file, page numbers)
- Recursive directory scanning
- Example:
  ```python
  loader = DocumentLoader("./data/documents")
  documents = loader.load_documents()
  ```

**rag/splitter.py** - Intelligent text chunking
- `TextSplitter`: Split documents into overlapping chunks
- `RecursiveCharacterTextSplitter` with configurable chunk size
- Preserves semantic coherence (splits on separators)
- Chunk overlap maintains context between chunks
- Example:
  ```python
  splitter = TextSplitter(chunk_size=1000, chunk_overlap=200)
  chunks = splitter.split_documents(documents)
  ```

**rag/embeddings.py** - Vector embeddings
- `EmbeddingManager`: Convert text to dense vectors
- Uses Google Generative AI embeddings (Gemini)
- Single text and batch embedding support
- Dimension detection and configuration management
- Example:
  ```python
  embeddings = EmbeddingManager(api_key="key")
  vector = embeddings.embed_text("What is AI?")
  vectors = embeddings.embed_documents(texts)
  ```

**rag/vector_store.py** - Vector database management
- `VectorStoreManager`: FAISS-based vector storage
- Create, save, and load vector indexes
- Similarity search with scoring
- Add documents to existing indexes
- Example:
  ```python
  store = VectorStoreManager(embeddings)
  store.create(documents)
  results = store.search("AI query", k=4)
  store.save()
  ```

**rag/retriever.py** - Context retrieval
- `KnowledgeRetriever`: Retrieve relevant documents
- Similarity-based search
- Format context for LLM consumption
- Metadata preservation
- Example:
  ```python
  retriever = KnowledgeRetriever(vector_store)
  docs = retriever.retrieve("What is machine learning?", k=4)
  context = retriever.format_retrieved_context(docs)
  ```

**rag/pipeline.py** - Complete RAG orchestration
- `RAGPipeline`: Combines all components
- End-to-end ingestion workflow
- Context retrieval with a single method call
- Vector store persistence management
- **Important**: Does NOT connect to LLM (by design - Phase 4+)
- Example:
  ```python
  pipeline = RAGPipeline()
  
  # Ingest documents
  count = pipeline.ingest_documents("./data/documents")
  print(f"Ingested {count} chunks")
  
  # Retrieve context
  context = pipeline.retrieve_context("How does transformer work?")
  print(context)
  ```

#### RAG Configuration

Add to `.env`:
```
# RAG Configuration
VECTOR_DB_PATH=./data/vectorstore
DOCUMENT_PATH=./data/raw
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EMBEDDING_MODEL=models/embedding-001
GEMINI_API_KEY=your_api_key_here
```

#### Example Workflow

```python
from rag import RAGPipeline

# Initialize pipeline
pipeline = RAGPipeline()

# Step 1: Load and process documents
chunks = pipeline.ingest_documents()
print(f"Processed {chunks} chunks")

# Step 2: Retrieve context for queries
context = pipeline.retrieve_context(
    "What are the key benefits of machine learning?"
)
print("Retrieved context:")
print(context)

# Step 3: Check pipeline status
status = pipeline.get_status()
print(f"Vector store initialized: {status['vector_store_initialized']}")
print(f"Documents loaded: {status['documents_loaded']}")
```

#### Vector Database: Why FAISS?

- **Speed**: Fast similarity search on CPU
- **Scalability**: Handles millions of vectors
- **No Server**: Runs locally, no external dependencies
- **Persistence**: Save/load indexes easily
- **Integration**: Works seamlessly with LangChain

#### Design Decisions

1. **Modular Components**: Each step (load, split, embed, store, retrieve) is independent
2. **Configuration-Driven**: All paths and parameters from settings
3. **No LLM Integration**: RAG pipeline is standalone (LLM integration in Phase 4+)
4. **Comprehensive Testing**: 35+ mocked tests covering all components
5. **Error Handling**: Graceful degradation with informative logging
6. **Type Safety**: Full type hints on all functions
7. **Metadata Preservation**: Track document sources and chunk IDs

### Phase 4: Single Agent Intelligence Layer ✓ Complete

Phase 4 implements the first intelligent AI agent that combines LLM generation with RAG retrieval. The KnowledgeAgent demonstrates how to create knowledge-grounded AI systems that provide accurate, source-backed answers while avoiding hallucinations.

#### What is an AI Agent vs. LLM?

| Aspect | LLM | AI Agent |
|--------|-----|---------|
| **Input** | Text prompt | User query |
| **Processing** | Pattern matching | Reasoning + retrieval + generation |
| **Knowledge** | Training data only | External knowledge base |
| **Reliability** | May hallucinate | Grounded in sources |
| **Transparency** | Black box | Can cite sources |
| **Use Case** | General conversation | Knowledge-specific tasks |

#### Phase 4: Agent Architecture

```mermaid
graph TD
    U["👤 User Query"] --> A["🤖 Knowledge Agent"]
    A --> V["Validate Input"]
    V --> R["📚 Retrieve Context<br/>(RAG)"]
    R --> P["Create Prompt<br/>(With Context)"]
    P --> L["🧠 LLM Generation<br/>(Gemini)"]
    L --> S["Structured Response"]
    S --> O["📋 AgentResponse<br/>(Answer + Sources + Confidence)"]
    
    style U fill:#e3f2fd
    style A fill:#fff9c4
    style V fill:#f3e5f5
    style R fill:#e8f5e9
    style P fill:#ffe0b2
    style L fill:#ffccbc
    style S fill:#c8e6c9
    style O fill:#b3e5fc
```

#### BaseAgent: Foundation for All Agents

**agents/base_agent.py** - Abstract base class
- Provides common agent interface
- Access to LLM client
- Input validation framework
- Logging infrastructure
- Error handling patterns

```python
from agents import BaseAgent

class CustomAgent(BaseAgent):
    def __init__(self, name: str):
        super().__init__(name)
    
    def run(self, query: str):
        self.validate_input(query)
        # Agent-specific logic
        pass
```

**BaseAgent Methods:**
- `initialize()`: Set up agent resources (LLM client, etc.)
- `is_initialized()`: Check readiness
- `validate_input()`: Ensure query is valid (non-empty, string type)
- `run()`: Abstract method for agent logic (overridden by subclasses)
- `get_info()`: Get agent metadata

#### KnowledgeAgent: Knowledge-Grounded Q&A

**agents/knowledge_agent.py** - Knowledge-grounded question answering

Combines RAG + LLM to answer questions using external knowledge:

**Workflow:**
1. **Validate Query**: Check input is non-empty and valid
2. **Retrieve Context**: Get relevant documents from vector store
3. **Create Prompt**: Construct LLM prompt with context
4. **Generate Answer**: Use LLM to create response
5. **Structure Response**: Return AgentResponse with sources

**Key Features:**
- Never answers without knowledge base support
- Cites sources for all information
- Confidence scoring based on document count
- Tracks metadata (docs retrieved, query/answer length)
- Graceful error handling

#### KnowledgeAgent Example

```python
from agents import KnowledgeAgent
from rag import RAGPipeline

# Initialize RAG pipeline
rag_pipeline = RAGPipeline()
rag_pipeline.ingest_documents("./data/documents")

# Create agent with vector store
agent = KnowledgeAgent(vector_store=rag_pipeline.vector_store)
agent.initialize()

# Answer a query
response = agent.run("What is the capital of France?")

print(f"Answer: {response.answer}")
print(f"Sources: {response.sources}")
print(f"Confidence: {response.confidence}")
print(f"Metadata: {response.metadata}")
```

**Output:**
```
Answer: According to the knowledge base, Paris is the capital of France.
Sources: ['geography.pdf', 'facts.pdf']
Confidence: 0.95
Metadata: {'documents_retrieved': 4, 'query_length': 45, 'answer_length': 82}
```

#### Agent Response Schema

**llm/schemas.py** - AgentResponse structure

```python
class AgentResponse(StructuredLLMResponse):
    answer: str              # The agent's answer
    sources: list[str]       # Source documents used
    confidence: float        # Confidence (0.0-1.0)
    metadata: dict          # Additional info
```

#### Agent Prompts

**llm/prompts/base_prompts.py** - KNOWLEDGE_AGENT_PROMPT

Defines agent behavior:
- Role: Knowledge-grounded assistant
- Instructions: Use ONLY provided context
- Rules: Cite sources, acknowledge uncertainty
- Format: Answer + Explanation + Sources + Confidence

```python
from llm.prompts import get_prompt

prompt = get_prompt("knowledge_agent")
# Use in agent generation
```

#### Agents Design Principles

1. **Modularity**: Each agent inherits from BaseAgent, can be developed independently
2. **Reusability**: BaseAgent provides common patterns for future agents
3. **Transparency**: Sources and confidence enable user trust
4. **Grounding**: Knowledge-based answers prevent hallucinations
5. **Composition**: Agents combine existing RAG and LLM modules
6. **Testability**: All components are mockable and testable

#### Agent Logging

Agents log key events for debugging and monitoring:
- Agent initialization
- Query validation
- Document retrieval (count and time)
- LLM generation
- Response creation
- Error handling

#### Complete Testing

**tests/test_agent.py** - 30 comprehensive tests

Coverage:
- ✅ BaseAgent creation and initialization (4 tests)
- ✅ Input validation (4 tests)
- ✅ Agent methods (3 tests)
- ✅ KnowledgeAgent creation (3 tests)
- ✅ Context retrieval (1 test)
- ✅ Response formatting (3 tests)
- ✅ Response creation and confidence (2 tests)
- ✅ Full workflow (2 tests)
- ✅ Configuration (2 tests)
- ✅ Prompt integration (1 test)
- ✅ Schema validation (3 tests)

All tests use mocks to isolate components and avoid external dependencies.

#### Why Agents Are Important

**Traditional LLM:**
```
Query → LLM → Answer (may hallucinate)
```

**Agent with RAG:**
```
Query → Retrieve → Context + Query → LLM → Answer (grounded in knowledge)
```

Agents enable:
- **Accuracy**: Answers backed by actual documents
- **Trust**: Sources are verifiable
- **Reliability**: Reduced hallucinations
- **Auditability**: Decision trail is visible
- **Scope**: Can handle domain-specific queries

#### Future Agent Types (Phase 5+)

The BaseAgent foundation enables:
- **ReasoningAgent**: Multi-step reasoning and problem-solving
- **AnalysisAgent**: Data analysis and insight generation
- **ClassificationAgent**: Document/query classification
- **SynthesisAgent**: Combining multiple sources
- **SupervisorAgent**: Multi-agent coordination

### Phase 5: LangGraph Workflow Engine ✓ Complete

Phase 5 introduces orchestration as a dedicated layer on top of existing components. The `KnowledgeGraph` coordinates query flow without duplicating agent, LLM, or retrieval logic.

#### Why LangGraph Is Needed

- Provides explicit workflow control instead of implicit sequential calls
- Enables shared state across multiple processing steps
- Adds conditional routing for branch decisions
- Establishes a scalable foundation for future multi-agent orchestration

#### Chain vs Graph

| Aspect | Chain | Graph |
|--------|-------|-------|
| Flow | Linear sequence | Node/edge state machine |
| Branching | Limited | Native conditional routing |
| State | Often implicit | Explicit shared state |
| Debuggability | Step-by-step only | Full path and node-level control |
| Scalability | Best for simple pipelines | Best for complex orchestration |

#### State Design (`graph/state.py`)

`AgentState` is the shared workflow state:

- `user_query: str` - original query entered by user
- `context: list` - retrieval context/documents used during execution
- `agent_response` - structured output returned by `KnowledgeAgent`
- `next_action: str` - routing hint for next workflow step
- `error: str | None` - error details if a node fails

#### Nodes (`graph/nodes.py`)

- `input_node`: Validates user input and initializes state routing
- `knowledge_agent_node`: Calls existing `KnowledgeAgent` and stores response
- `response_node`: Finalizes output state for caller

Each node receives `AgentState`, updates it, and returns it.

#### Edges (`graph/edges.py`)

- `should_retrieve(state)`: Conditional router from input step
- For Phase 5, routes knowledge queries to `knowledge_agent_node`
- If validation fails, routes directly to `response_node`

#### Workflow Assembly (`graph/workflow.py`)

`KnowledgeGraph` responsibilities:

- Build `StateGraph(AgentState)`
- Register nodes
- Register start/conditional/terminal edges
- Compile and execute workflow

Execution path:

```mermaid
graph TD
  S[START] --> I[Input Node]
  I --> K[Knowledge Agent Node]
  K --> R[Response Node]
  R --> E[END]
```

#### Example Execution

```python
from graph.workflow import KnowledgeGraph

graph = KnowledgeGraph(knowledge_agent=agent)
state = graph.run("How does retrieval-augmented generation work?")

if state["error"]:
  print("Workflow failed:", state["error"])
else:
  print(state["agent_response"].answer)
```

#### Phase 5 Tests

`tests/test_graph.py` validates:

- State creation
- Node execution
- Workflow compilation
- Complete graph execution
- Error handling

All tests use mocks; no real API calls are made.

### Phase 6: Multi-Agent System ✓ Complete

Phase 6 transforms the orchestration layer into a supervisor-coordinated multi-agent system while reusing existing LLM, RAG, BaseAgent, and LangGraph components.

#### Why Multiple Agents

- Separates responsibilities into specialized units
- Improves modularity and testability
- Enables parallel execution for faster, composable workflows
- Provides a scalable base for future team-of-agents patterns

#### Phase 6 Agent Responsibilities

- `SupervisorAgent`: analyzes intent and chooses downstream agents
- `RetrievalAgent`: reuses existing RAG retriever to fetch evidence
- `ReasoningAgent`: synthesizes analysis from query + retrieved context
- `VerificationAgent`: validates reasoning and computes confidence

#### Supervisor + Parallel Aggregator Pattern

```mermaid
graph TD
  S[START] --> I[Input Node]
  I --> SUP[Supervisor Node]
  SUP --> R[Retrieval Agent Node]
  SUP --> REA[Reasoning Agent Node]
  SUP --> V[Verification Agent Node]
  R --> A[Aggregator Node]
  REA --> A
  V --> A
  A --> RESP[Response Node]
  RESP --> E[END]
```

#### State Extensions

`graph/state.py` extends state with:

- `retrieved_documents`
- `retrieval_output`
- `reasoning_output`
- `verification_output`
- `final_answer`

Backward compatibility is preserved with existing fields from Phase 5.

#### Aggregation Logic

The aggregator combines:

- retrieval output (sources and context)
- reasoning output (analysis)
- verification output (confidence)

Then it creates final structured `AgentResponse` for downstream response handling.

#### Phase 6 Tests

`tests/test_multi_agent.py` validates:

- supervisor decision logic
- retrieval agent behavior
- reasoning agent behavior
- verification agent behavior
- aggregation behavior
- full multi-agent workflow execution

All tests are mocked and avoid real API calls.

### Phase 7: Tool Calling + MCP-Ready Architecture ✓ Complete

Phase 7 introduces external action capability with a reusable tool framework and ActionAgent execution node.

#### Why Tools Are Required

- LLM-only agents can generate answers but cannot perform external actions
- Tools enable file operations, persistence, and external lookups
- Tool interfaces make agent behavior operational, not just conversational

#### Agent vs LLM (Action Capability)

- LLM: predicts text
- Agent: decides and coordinates
- Tool-enabled agent: performs actions and returns results

Execution shift in Phase 7:

`Agent -> Answer` becomes `Agent -> Tool -> Action -> Result`

#### Tool Architecture

- `BaseTool` defines a shared execution and validation contract
- `ToolRegistry` provides registration, retrieval, listing, and execution
- `FileTool` supports read/write/report actions
- `SearchTool` provides mocked search interface (future API ready)
- `DatabaseTool` provides SQLite insert/query operations
- `ActionAgent` selects and executes tools through the registry

#### MCP Concept (Phase 7 Scope)

This phase does not implement a full MCP server. Instead, it implements an MCP-compatible architecture:

- standardized tool contracts
- centralized registry and discovery
- structured request/response payloads
- separable execution layer ready for MCP transport integration later

#### Tool-Calling Diagram

```mermaid
graph TD
  A[Agent] --> R[Tool Registry]
  R --> T1[File Tool]
  R --> T2[Search Tool]
  R --> T3[Database Tool]
  T1 --> E[External Systems]
  T2 --> E
  T3 --> E
```

#### Graph Integration

Workflow now includes `action_agent_node` between parallel agents and aggregation:

`Supervisor -> Conditional Routing -> Agents -> Action Agent -> Aggregator -> Response`

State is extended with:

- `tool_request`
- `tool_result`
- `action_output`

#### Phase 7 Tests

- `tests/test_tools.py`: tool base, registry, file/search/database operations
- `tests/test_action_agent.py`: action selection/execution and action node behavior

All tests are mocked where needed and do not call external APIs.

### Phase 8: Memory System ✓ Complete

Phase 8 introduces persistent memory capabilities so agents can retain context across interactions.

#### Why AI Agents Need Memory

- Continuity: maintain conversation coherence across turns
- Personalization: reuse useful prior information
- Efficiency: avoid rediscovering the same context repeatedly
- Reliability: preserve validated outputs for future recall

#### Short-Term vs Long-Term Memory

- Short-term memory: session-bound message history for immediate context
- Long-term memory: durable memory items searchable by relevance

#### Memory Architecture

- `memory/schemas.py`: `MemoryItem`, `ConversationMessage`
- `memory/storage.py`: SQLite storage (`save`, `get`, `search`, `delete` + message helpers)
- `memory/short_term.py`: session history (`add_message`, `get_history`, `clear`)
- `memory/long_term.py`: semantic-compatible durable memory (`store_memory`, `search_memory`)
- `memory/manager.py`: unified interface (`remember`, `recall`, `get_context`)

```mermaid
graph TD
  A[Agent] --> M[Memory Manager]
  M --> S[Short-Term Memory]
  M --> L[Long-Term Memory]
  S --> ST[(SQLite Storage)]
  L --> ST
```

#### Agent Integration

Agents integrate memory through `BaseAgent` helper methods:

- Before execution: recall memory context (`_recall_memory_context`)
- After execution: persist interaction (`_remember_interaction`)

`KnowledgeAgent` and `ActionAgent` now use `MemoryManager` directly through this shared abstraction.

#### Graph State Extensions

`graph/state.py` now includes memory-related fields:

- `conversation_id`
- `memory_context`
- `previous_messages`

#### Phase 8 Tests

`tests/test_memory.py` validates:

- memory schema validation
- SQLite storage save/get/search/delete
- short-term message history behavior
- long-term store/search behavior
- memory manager remember/recall/context behavior

All tests use local storage and mocks where needed.

### Phase 9: Evaluation + Reliability Layer ✓ Complete

Phase 9 introduces comprehensive evaluation and quality metrics so the system can measure reliability, detect hallucinations, assess retrieval quality, and monitor agent performance.

#### Why Evaluation Matters

- **Reliability**: Measure how trustworthy responses are
- **Hallucination Detection**: Identify when agents make unsupported claims
- **Quality Assurance**: Track response quality across all dimensions
- **Production Readiness**: Detect degradation and ensure consistent output
- **Data-Driven Improvement**: Identify weak areas for targeted enhancement

#### Evaluation Components

The evaluation layer measures four distinct dimensions:

1. **Response Quality** (35% weight)
   - Relevance to query
   - Completeness of answer
   - Clarity of explanation
   - Appropriate response length
   - Grammar and structure

2. **Retrieval Quality** (25% weight)
   - Context relevance to query
   - Document usefulness
   - Optimal document count (3-5 is ideal)

3. **Hallucination Risk** (25% weight)
   - What percentage of response is grounded in context
   - Unsupported claims detection
   - Confidence scoring

4. **Agent Performance** (10% weight)
   - Supervisor routing success
   - Agent execution success
   - Tool invocation success
   - Execution time efficiency

#### Scoring Formula

Each dimension produces a 0.0–1.0 score. Overall quality combines them:

```
overall_score = 0.40 × response_score
              + 0.25 × retrieval_score
              + 0.25 × (1 - hallucination_score)
              + 0.10 × agent_score
```

Higher = better. Hallucination score is inverted (lower risk is better).

#### Evaluation Architecture

```mermaid
graph TD
  Query["Query + Response + Context"]
  Query --> RE["ResponseEvaluator"]
  Query --> RtE["RetrievalEvaluator"]
  Query --> HE["HallucinationDetector"]
  Query --> AE["AgentEvaluator"]
  
  RE --> RM["5 Response Metrics"]
  RtE --> RtM["4 Retrieval Metrics"]
  HE --> HM["4 Hallucination Metrics"]
  AE --> AM["4 Agent Metrics"]
  
  RM --> EM["EvaluationManager"]
  RtM --> EM
  HM --> EM
  AM --> EM
  
  EM --> SR["Store in SQLite"]
  EM --> R["EvaluationResult<br/>with overall_score"]
  SR --> DB["evaluation.db"]
  
  R --> RG["Reporter"]
  DB --> RG
  RG --> Report["report.json<br/>with trends & recommendations"]
```

#### Metric Computation

12 heuristic functions measure all components:

- `compute_relevance_score(query, response)`: keyword overlap + semantic similarity
- `compute_completeness_score(query, response)`: query complexity vs response depth
- `compute_clarity_score(response)`: sentence structure analysis
- `compute_length_score(query, response)`: appropriateness relative to query
- `compute_grammar_score(response)`: punctuation balance, capitalization
- `compute_context_relevance_score(query, docs)`: average document relevance
- `compute_document_usefulness_score(query, docs)`: relevance + quality
- `compute_supported_ratio(response, context)`: keyword matching against context
- `compute_hallucination_risk(response, context)`: 1.0 - supported_ratio
- `extract_unsupported_segments(response, context)`: list unsupported sentences

#### Evaluation Storage

SQLite database (`data/processed/evaluation.db`) stores:

- Evaluation ID (UUID)
- Query text
- Component scores (response, retrieval, hallucination, agent)
- Overall score
- Timestamp (ISO format UTC)
- Metadata (JSON) with detailed metrics

Query interface includes:

- `save_result(EvaluationResult)` → bool
- `get_result(id)` → EvaluationResult | None
- `search_results(pattern, limit)` → list
- `get_statistics()` → aggregated stats
- Full-text search support

#### Graph Integration

The evaluation node executes after all processing:

**Single-Agent Workflow**: `knowledge_agent_node` → `evaluation_node` → `response_node`

**Multi-Agent Workflow**: `aggregator_node` → `evaluation_node` → `response_node`

Each workflow automatically:
- Computes execution time
- Calls `EvaluationManager.evaluate()`
- Updates state with `evaluation_result`, `quality_score`, `agent_metrics`
- Logs quality metrics

#### Usage Example

```python
from evaluation import EvaluationManager

# Create manager (creates SQLite storage automatically)
manager = EvaluationManager()

# Evaluate a response
result = manager.evaluate(
    query="What is RAG?",
    response="RAG is Retrieval-Augmented Generation...",
    context_docs=["RAG enables systems to use external knowledge..."],
    state={"routing_success": True, "tools_used": 2},
    execution_time=0.45
)

# Access scores
print(f"Quality: {result.overall_score:.2f}")
print(f"Hallucination Risk: {result.metadata['hallucination_risk']:.2f}")

# Generate comprehensive report
manager.generate_report("./eval_report.json")

# Get statistics
stats = manager.get_statistics()
print(f"Avg Quality: {stats['avg_overall']:.2f}")
```

#### Phase 9 Tests

`tests/test_evaluation.py` validates all components with 26 tests:

**Schema Tests** (2 tests)
- EvaluationResult creation and score validation

**Metric Tests** (6 tests)
- Relevance, completeness, clarity scoring
- Supported ratio and hallucination risk
- Overall score computation

**Evaluator Tests** (10 tests)
- ResponseEvaluator: good vs poor responses
- RetrievalEvaluator: relevant, sparse, irrelevant docs
- HallucinationDetector: grounded, hallucinated, no-context scenarios
- AgentEvaluator: success and failure execution paths

**Storage Tests** (3 tests)
- Save/retrieve results
- Search functionality
- Statistics aggregation

**Manager Tests** (3 tests)
- Comprehensive evaluation orchestration
- Statistics generation
- Report generation with trends

**Integration Tests** (2 tests)
- Progressive evaluation tracking
- (Workflow integration skipped - requires full system)

All 26 tests pass. 1 skipped for standalone testing.

## Development Workflow

### For Future Development:

1. Create a new branch: `git checkout -b feature/your-feature`
2. Implement your changes
3. Add tests: `tests/test_your_feature.py`
4. Run tests: `pytest`
5. Format code: `black . && isort .`
6. Type check: `mypy .`
7. Commit: `git commit -m "Add your feature"`
8. Push: `git push origin feature/your-feature`

## Project Standards

- **Language**: Python 3.11+
- **Type Hints**: Full type annotations required
- **Documentation**: Docstrings for all modules, classes, and functions
- **Testing**: pytest for unit and integration tests
- **Code Style**: Black for formatting, isort for imports
- **Logging**: loguru for all logging needs

## Troubleshooting

### Virtual environment not activating?

```bash
# Recreate virtual environment
rm -rf venv
python -m venv venv
source venv/bin/activate  # macOS/Linux
# or
venv\Scripts\activate  # Windows
```

### Dependencies installation fails?

```bash
# Upgrade pip
python -m pip install --upgrade pip

# Install requirements with verbose output
pip install -r requirements.txt -v
```

### Tests failing?

```bash
# Ensure .env file exists
cp .env.example .env

# Run tests with verbose output
pytest -v

# Run specific test
pytest tests/test_config.py::test_settings_load_with_defaults -v
```

## Next Steps

1. ✓ Phase 1 foundation is complete
2. ✓ Phase 2 LLM Intelligence Layer is complete
3. ✓ Phase 3 RAG Pipeline is complete
4. ✓ Phase 4 Single Agent is complete
5. ✓ Phase 5 LangGraph Workflow is complete
6. ✓ Phase 6 Multi-Agent System is complete
7. ✓ Phase 7 Tool Calling is complete
8. ✓ Phase 8 Memory System is complete
9. ✓ Phase 9 Evaluation + Reliability is complete
10. (Coming) Phase 10 API and deployment

## What is NOT Implemented Yet

The following features are intentionally postponed to future phases:

**Phase 10+ API & Deployment Features:**
- FastAPI REST API endpoints
- Authentication and authorization
- Database ORM integration
- Docker containerization
- Cloud deployment (GCP/Azure/AWS)
- Frontend UI
- Production monitoring and observability

**Future Platform Enhancements:**
- Full MCP server implementation and protocol transport
- Advanced memory retrieval/ranking and retention policies
- Enterprise guardrails, policy enforcement, and audit trails
- Evaluation dashboards and automated quality gates

## Phase 2 Testing

To test the Phase 2 implementation:

```bash
# Run all LLM tests
pytest tests/test_llm.py -v

# Run specific test class
pytest tests/test_llm.py::TestPromptManagement -v

# Run with coverage
pytest tests/test_llm.py --cov=llm

# Run all tests
pytest -v
```

All tests use mocking and do NOT call real Gemini API.

## Using the LLM Client

### Setup

1. Get Gemini API key from https://makersuite.google.com/app/apikey
2. Add to .env: `GEMINI_API_KEY=your_key`
3. Set model: `LLM_MODEL=gemini-3.5-flash-lite` (or other models)

### Basic Usage

```python
from llm import get_llm_client

# Get client
client = get_llm_client()

# Check if initialized
if client.is_initialized():
    # Generate response
    response = client.generate("What is machine learning?")
    print(response.content)
    print(f"Success: {response.success}")
```

### Advanced Usage

```python
from llm import get_llm_client, get_prompt
from llm.schemas import AnalysisResponse

client = get_llm_client()

# Use prompt templates
response = client.generate_using_template(
    "reasoning",
    "Should we implement feature X?"
)

# Get structured response
analysis = client.generate_structured(
    "Analyze the pros and cons",
    AnalysisResponse
)

# View available prompts
from llm.prompts import list_available_prompts
print(list_available_prompts())
```

## Contributing Guidelines

- Maintain clean, readable code
- Add tests for new features
- Update documentation
- Follow the established architecture
- No breaking changes without discussion

## License

[Add your license here]

## Contact

For questions or suggestions, please reach out to the project maintainer.

---

**Note**: Phase 1 and Phase 2 of KnowledgeOS are complete. The LLM Intelligence Layer is ready for Phase 3 RAG pipeline integration.
