# KnowledgeOS

**Resumable AI knowledge workflows with evidence validation and approval-gated actions.**

KnowledgeOS is a local engineering prototype that combines retrieval-augmented
generation with durable orchestration. It demonstrates what happens when a model
call fails, a process restarts, or an action needs human approval — not just how
to generate an answer.

## Architecture

```mermaid
flowchart TD
    U[Client / FastAPI] --> P[Plan: task class]
    P -->|direct| G[Generate structured answer]
    P -->|knowledge or action| R[MiniLM + FAISS retrieval]
    R --> G
    G -->|direct| F[Completed]
    G --> V[Validate evidence IDs and exact quotes]
    V -->|unverifiable| X[Abstain]
    V -->|knowledge| F
    V -->|action| A[Await explicit approval]
    A -->|reject| J[Rejected]
    A -->|approve| W[Atomic note and checkpoint transaction]
    W --> F
    P -.-> S[(SQLite run state / trace)]
    R -.-> S
    G -.-> S
    V -.-> S
    W -.-> S
```

- **Durability:** Pydantic state, UUID run IDs, SQLite WAL checkpoints,
  expiring worker leases and bounded attempts. Resume skips completed steps.
- **Evidence:** structured answers cite retrieved passages by ID and exact quote;
  an invalid citation triggers abstention.
- **Actions:** explicit approval; a local note and its checkpoint share a
  transaction and run-ID uniqueness constraint.
- **Compatibility:** existing LangGraph query pipeline, provider adapters,
  conversation memory and evaluation remain available via `/api/v1/query`.

## Quick start

Python **3.11 or 3.12**. From the repository root:

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 1. Offline demo (no API key or index)

```bash
python -m durable.demo
python -m pytest -q
python -m durable.benchmark --repeats 20
```

The demo pauses after retrieval, recreates the engine against the same database,
injects a generation timeout, retries, requests approval and completes the note.
The printed trace shows the actual transitions. Its backend is deterministic.

### 2. Live demo (Groq + FAISS)

Copy `.env.example` to `.env` (PowerShell: `Copy-Item .env.example .env`;
Linux/macOS: `cp .env.example .env`). Set these values locally:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your_api_key
GROQ_MODEL=openai/gpt-oss-20b
VECTOR_DB_PATH=data/processed/demo_index
```

Use a key from [Groq Console](https://console.groq.com/keys). The alternative
Gemini adapter accepts `LLM_PROVIDER=gemini`, `GEMINI_API_KEY` and `LLM_MODEL`;
only Groq was live-verified in this release. Never commit `.env`.

Build an index from the checked-in synthetic sample. The first embedding load
downloads the MiniLM model. The dedicated demo index avoids overwriting a
personal index:

```bash
python -c "from rag import RAGPipeline; print(RAGPipeline(vector_db_path='data/processed/demo_index').ingest_documents('examples/documents'))"
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs). Under durable runs:

1. POST `/api/v1/runs` with
   `{"query":"What does the document say about SQLite transactions?","task":"action"}`.
2. POST `/api/v1/runs/{run_id}/resume?max_steps=2` to checkpoint after retrieval.
3. POST `/api/v1/runs/{run_id}/resume` to generate and verify. Inspect the exact
   evidence quote. A valid answer pauses in `awaiting_approval`.
4. POST `/api/v1/runs/{run_id}/approval` with `{"approve":true}`, then resume.
   A repeated resume should return the same completed state and note ID.
5. GET `/api/v1/runs/{run_id}/trace` to see the ordered events.

The API is intentionally local-only and unauthenticated. Do not expose it to an
untrusted network. Generated indexes, run databases, private documents and keys
must remain local. Only load a FAISS index that you generated yourself.

## Evaluation

[Measured fixture report](docs/durable_benchmark.json) — 20 repetitions of seven
scenarios per mode (280 runs). Scenarios include nominal behavior, injected
timeouts, malformed output, empty evidence, invalid citations and outage.

| Metric | Monolithic baseline | Checkpointed adaptive |
|---|---:|---:|
| Scenario-specific expected outcomes | 120/140 | 140/140 |
| Retrieval calls per transient generation failure | 2 | 1 |
| Generation calls per transient failure | 2 | 2 |
| Happy-path median fixture latency | 0.738 ms | 1.751 ms |

The expected-outcome metric includes correct abstention and explicit failure, not
answer accuracy. Fixture latency measures local orchestration and persistence,
not external LLM response time. No billed-token or production-latency claim.

**Verified:** 211 passing tests and one skipped on Linux/Python 3.12 after
portfolio cleanup (including real FAISS build/save/reload with deterministic
embeddings). Before cleanup, 209 tests passed and one was skipped on
Windows/Python 3.11. Live Windows smoke testing confirmed
Groq generation, a rebuilt MiniLM/FAISS index, quote validation, approval and
idempotent completion. The note remained unchanged across repeated resume.

## Project layout

| Directory | Responsibility |
|---|---|
| `durable/` | Checkpoint engine, API, backend adapter, fault demo and benchmark |
| `graph/`, `agents/` | Existing LangGraph and agent components |
| `rag/` | Document ingestion, embeddings and FAISS retrieval |
| `llm/` | Gemini and Groq provider adapters |
| `memory/`, `evaluation/` | Existing conversation memory and quality heuristics |
| `examples/documents/` | Synthetic, shareable demo inputs |
| `tests/` | Regression and integration tests |

[Design notes, workflow trace and interview tradeoffs](docs/durable-workflows.md)

**Limitations:** exact quote verification checks provenance, not factual truth or
semantic entailment. SQLite is a single-host choice; read-only provider calls can
be replayed after an expired lease. The budget limits attempts rather than
wall-clock time. Exactly-once external side effects, authentication and
distributed orchestration are outside the scope of this prototype.
