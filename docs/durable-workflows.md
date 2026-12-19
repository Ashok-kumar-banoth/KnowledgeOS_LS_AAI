# Durable execution: architecture and experiment

KnowledgeOS v1 had a LangGraph query pipeline, vector retrieval, provider-neutral
LLM client, memory and evaluation. Its supervisor decision was advisory (the
graph edges were fixed); exceptions could flow into later stages; query keywords
could invoke writes; there was no run-level checkpoint. The new optional durable
run API reuses RetrievalAgent and the structured LLM client but implements a small
explicit SQLite state machine rather than adding a second checkpoint framework.
The legacy /query endpoint remains available; automatic write actions are now
blocked there. Explicit programmatic ToolRegistry/ActionAgent usage is unchanged.

```mermaid
flowchart TD
    A[Create run] --> P[Plan]
    P -->|direct| G[Generate]
    P -->|knowledge or action| R[Retrieve]
    R --> G
    G -->|direct| Z[Complete]
    G -->|knowledge or action| V[Check exact quotes]
    V -->|unsupported| Z
    V -->|valid knowledge| Z
    V -->|valid action| H[Await approval]
    H -->|reject| X[Rejected]
    H -->|approve| W[Atomic local note + checkpoint]
    W --> Z
    P -. checkpoint .-> D[(SQLite)]
    R -. checkpoint .-> D
    G -. checkpoint .-> D
    V -. checkpoint .-> D
    W -. checkpoint .-> D
```

## Try it offline

```sh
python -m durable.demo
python -m durable.benchmark --repeats 20 --output docs/durable_benchmark.json
python -m unittest tests.test_durable -v
```

Demo recreates the engine after durable retrieval, injects a generation timeout,
retries without re-retrieval, pauses for approval, then commits a local note.
Trace shows each committed step and retry. Use `--db data/processed/demo.sqlite`
to keep the demonstration database. No LLM key, vector index or GPU is needed
for this demo.

## API (local trusted development only)

Start the original app with configured credentials and a locally built vector
index, then use Swagger at /docs. All run control endpoints have prefix
`/api/v1/runs`.

| Method and suffix | Purpose |
|---|---|
| POST / | Create run (query, task: auto/direct/knowledge/action, budget) |
| POST /{run_id}/resume?max_steps=2 | Execute at most two attempts and checkpoint |
| GET /{run_id} | Current persisted state, exact proposed note, evidence |
| POST /{run_id}/approval | JSON {"approve": true} or false; only when waiting |
| GET /{run_id}/trace | Ordered events including retries and timings |

Use the returned UUID for subsequent requests. A resume on a terminal run does
not execute again. A duplicate active worker gets HTTP 409. The API does not
authenticate callers; never expose it publicly or treat approval as identity
verification. The single mode is an experimental monolithic baseline, not a
verified-answer path, and rejects action tasks.

## Invariants and tradeoffs

* A run ID is distinct from conversation ID. Durable state is per-run; conversation
  memory is separate and not injected into the durable workflow. SQLite stores
  JSON checkpoints, not pickles. Do not share the DB; it contains private content.
* A short BEGIN IMMEDIATE transaction reserves an attempt and a lease before
  dispatch. Slow reads/generation happen outside the transaction. On process loss
  the lease expires (180 s default); takeover charges another attempt and fences
  stale results. Read-only calls may repeat after a crash and incur cost.
* Budget (default 8, max 30) counts attempts, including plan/verify and abandoned
  leases; each stage allows at most three attempts. This is NOT a wall-clock
  deadline, and underlying provider SDKs may internally retry. A synchronous
  adapter call can outlive the lease. No distributed exactly-once promise.
* Note insertion and final checkpoint share a SQLite transaction. Unique run_id
  is the idempotency key. The only supported durable side effect is a local note;
  arbitrary file writes or external actions need separately designed idempotency.
* For known evidence the verifier requires nonempty exact quotes with matching
  evidence IDs. It checks provenance, not entailment or truth. Missing evidence or
  unverifiable quotes yield an abstention. Reasoning output remains untrusted.
* Use a direct route for explicit brainstorm/rewrite tasks; all other automatic
  routes default to knowledge. Actions must be explicitly selected. No LLM router
  or vector-store migration is needed. Legacy memory/evaluation remain intact.
* SQLite is suited to a single-host prototype; multi-host deployments require
  identity/authorization, encryption/retention, a more robust job scheduler,
  provider request deadlines, and a database designed for distributed workers.

## Controlled evaluation

The JSON report records 20 repetitions of seven scenarios for each mode (280
total runs), with the same deterministic backend and fresh run IDs. Single mode
uses a monolithic retrieve+generate attempt; adaptive mode saves the intermediate
evidence and checks quotes. Success is scenario-specific: a supported answer for
normal/transient faults, safe abstention for empty/bad evidence, explicit failure
for outage, and the expected draft for direct tasks. The outage is not counted
as successful question answering.

| Mode | Expected outcomes | Retry retrieval calls per transient fault | Generation calls per transient fault |
|---|---:|---:|---:|
| Single | 120/140 | 2 | 2 |
| Adaptive | 140/140 | 1 | 2 |

Adaptive avoids repeated retrieval after generation timeout/malformed output,
and rejects fabricated evidence IDs (single baseline does not). It also avoids
generation when retrieval is empty. Happy-path SQLite median time and per-case
timings are in durable_benchmark.json. The fixture benchmark is intentionally
not a real model-quality, semantic grounding or production latency benchmark.
There are no paid API calls or measured tokens; generation calls are a cost proxy,
not a dollar or token estimate. More checkpoints add overhead for easy tasks.

Full offline regression with Python 3.12.16, CPU PyTorch 2.5.1 and
HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1: **209 passed, 1 skipped** (15.13 s).
Windows/Python 3.11.9 regression after explicitly closing test SQLite connections:
**209 passed, 1 skipped** (87.42 s). A live Windows smoke test used Groq
GPT-OSS 20B and a freshly built MiniLM/FAISS index over one synthetic document.
Direct generation completed in two attempts; an evidence-backed note paused
for approval after four attempts, completed after five and returned the same
note ID and attempt count on repeated resume. This is a functional smoke test,
not a live accuracy or latency benchmark.

The repository now includes that synthetic document under `examples/documents`.
Follow the README to build your own index rather than loading previously
generated artifacts. FAISS deserialization uses pickle; load only an index
that you created and trust.

Portfolio cleanup regression on Linux/Python 3.12.16: **211 passed, 1 skipped**
(15.74 s). The two additional tests verify current model defaults and real
FAISS creation, persistence, reload and retrieval over the synthetic sample with
deterministic embeddings (no model download). The live Groq configuration
remains the one previously verified on Windows. Gemini default was updated, but
its live adapter and Docker deployment were not re-tested.
