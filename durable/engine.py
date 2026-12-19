"""Checkpointed, bounded orchestration with transactionally applied local actions.

Run state is JSON, never pickle. Agent calls are read-only and run outside SQLite
transactions. A lease fences stale workers; attempts are charged before dispatch.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Evidence(StrictModel):
    id: str = Field(min_length=1)
    source: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Citation(StrictModel):
    evidence_id: str
    quote: str = Field(min_length=1)


class Answer(StrictModel):
    text: str = Field(min_length=1)
    citations: list[Citation] = Field(default_factory=list)
    abstained: bool = False


class RunState(StrictModel):
    run_id: str
    query: str
    task: Literal["direct", "knowledge", "action"]
    mode: Literal["adaptive", "single"]
    stage: str
    status: Literal["ready", "running", "awaiting_approval", "completed", "failed", "rejected"]
    budget: int
    attempts: int = 0
    stage_attempts: int = 0
    evidence: list[Evidence] = Field(default_factory=list)
    answer: Answer | None = None
    approved: bool = False
    note_id: str | None = None
    error: str | None = None


class Backend(Protocol):
    def retrieve(self, query: str) -> list[dict]: ...
    def answer(self, query: str, evidence: list[Evidence], task: str) -> dict: ...


class Conflict(RuntimeError):
    """Another worker owns the lease or the transition is invalid."""


def classify(query: str) -> str:
    """Conservative default: ground all queries unless explicitly direct."""
    return "direct" if query.casefold().startswith(("brainstorm ", "rewrite ", "summarize this:")) else "knowledge"


def evidence_valid(answer: Answer, evidence: list[Evidence]) -> bool:
    """Check exact quote provenance, not semantic entailment."""
    if answer.abstained:
        return not answer.citations
    by_id = {item.id: item.text for item in evidence}
    return bool(answer.citations) and all(
        citation.quote.strip() and citation.quote in by_id.get(citation.evidence_id, "")
        for citation in answer.citations
    )


class Engine:
    def __init__(self, path: str | Path, backend: Backend, *, lease_seconds: float = 180,
                 clock=time.time):
        if lease_seconds <= 0:
            raise ValueError("lease must be positive")
        self.path = str(path)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.backend, self.lease_seconds, self.clock = backend, lease_seconds, clock
        with self._db() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY, state TEXT NOT NULL,
                    lease TEXT, expires REAL
                );
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY, run_id TEXT NOT NULL,
                    stage TEXT NOT NULL, event TEXT NOT NULL,
                    at REAL NOT NULL, duration_ms REAL, detail TEXT
                );
                CREATE INDEX IF NOT EXISTS events_run ON events(run_id, seq);
                CREATE TABLE IF NOT EXISTS notes (
                    run_id TEXT PRIMARY KEY, body TEXT NOT NULL
                );
            """)

    @contextmanager
    def _db(self):
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                yield db
        finally:
            db.close()

    def _event(self, db, state, event, duration=None, detail=None):
        db.execute("INSERT INTO events(run_id,stage,event,at,duration_ms,detail) VALUES(?,?,?,?,?,?)",
                   (state.run_id, state.stage, event, self.clock(), duration, detail))

    def _load(self, db, run_id):
        row = db.execute("SELECT state,lease,expires FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(run_id)
        return RunState.model_validate_json(row[0]), row[1], row[2]

    def _save(self, db, state, lease=None, expires=None):
        db.execute("UPDATE runs SET state=?,lease=?,expires=? WHERE id=?",
                   (state.model_dump_json(), lease, expires, state.run_id))

    def create(self, query: str, *, task="auto", mode="adaptive", budget=8) -> RunState:
        if not query.strip() or len(query) > 5000 or not 1 <= budget <= 30:
            raise ValueError("query must be nonempty, <=5000 characters; budget 1..30")
        task = classify(query) if task == "auto" else task
        if mode == "single" and task == "action":
            raise ValueError("actions require adaptive mode")
        state = RunState(run_id=str(uuid4()), query=query.strip(), task=task, mode=mode,
                         stage="single" if mode == "single" else "plan", status="ready", budget=budget)
        with self._db() as db:
            db.execute("INSERT INTO runs(id,state) VALUES(?,?)", (state.run_id, state.model_dump_json()))
            self._event(db, state, "created")
        return state

    def get(self, run_id: str) -> RunState:
        with self._db() as db:
            return self._load(db, run_id)[0]

    def trace(self, run_id: str) -> list[dict]:
        with self._db() as db:
            self._load(db, run_id)
            db.row_factory = sqlite3.Row
            return [dict(row) for row in db.execute(
                "SELECT seq,stage,event,at,duration_ms,detail FROM events WHERE run_id=? ORDER BY seq", (run_id,))]

    def decide(self, run_id: str, approve: bool) -> RunState:
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            state, _, _ = self._load(db, run_id)
            if state.status != "awaiting_approval":
                raise Conflict("run is not awaiting approval")
            state.approved = approve
            state.status = "ready" if approve else "rejected"
            self._event(db, state, "approved" if approve else "rejected")
            self._save(db, state)
            return state

    def resume(self, run_id: str, *, max_steps=30) -> RunState:
        if not 1 <= max_steps <= 30:
            raise ValueError("max_steps must be 1..30")
        for _ in range(max_steps):
            state = self.step(run_id)
            if state.status != "ready":
                return state
        return state

    def step(self, run_id: str) -> RunState:
        lease = str(uuid4())
        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            state, previous, expires = self._load(db, run_id)
            if state.status not in ("ready", "running"):
                return state
            if previous and expires > self.clock():
                raise Conflict("run currently leased")
            if previous:
                self._event(db, state, "lease_expired")
            if state.attempts >= state.budget or state.stage_attempts >= 3:
                state.status, state.error = "failed", "attempt budget exhausted"
                self._event(db, state, "failed", detail=state.error)
                self._save(db, state)
                return state
            state.attempts += 1
            state.stage_attempts += 1
            state.status = "running"
            self._save(db, state, lease, self.clock() + self.lease_seconds)
            self._event(db, state, "started")

        stage = state.stage
        started = time.perf_counter()
        error = None
        try:
            self._execute(state)
        except (TimeoutError, ConnectionError, ValidationError, ValueError, RuntimeError) as exc:
            # Persist class only: provider errors may contain private context or credentials.
            error = type(exc).__name__
        except Exception as exc:
            error = type(exc).__name__
        elapsed = (time.perf_counter() - started) * 1000

        with self._db() as db:
            db.execute("BEGIN IMMEDIATE")
            current, owner, _ = self._load(db, run_id)
            if owner != lease:
                raise Conflict("lease replaced; stale result discarded")
            if error:
                state = current
                state.error = error
                state.status = "failed" if state.attempts >= state.budget or state.stage_attempts >= 3 else "ready"
                self._event(db, state, "failed" if state.status == "failed" else "retry", elapsed, error)
            else:
                # A local note and its checkpoint are committed together. Retrying
                # this transaction cannot create a second row for the same run.
                if stage == "action":
                    db.execute("INSERT INTO notes(run_id,body) VALUES(?,?) ON CONFLICT(run_id) DO NOTHING",
                               (run_id, state.answer.text))
                    state.note_id = run_id
                next_stage = state.stage
                state.stage = stage
                self._event(db, state, "succeeded", elapsed)
                state.stage = next_stage
                state.stage_attempts, state.error = 0, None
            self._save(db, state)
            return state

    def _retrieve(self, query):
        evidence = [Evidence.model_validate(item) for item in self.backend.retrieve(query)]
        if len({item.id for item in evidence}) != len(evidence):
            raise ValueError("duplicate evidence IDs")
        return evidence

    def _answer(self, state):
        return Answer.model_validate(self.backend.answer(state.query, state.evidence, state.task))

    def _execute(self, state):
        state.status = "ready"
        match state.stage:
            case "plan":
                state.stage = "answer" if state.task == "direct" else "retrieve"
            case "single":
                # Baseline uses identical retrieval and generation, but one
                # monolithic attempt, no separate verifier or saved intermediate.
                if state.task != "direct":
                    state.evidence = self._retrieve(state.query)
                state.answer = self._answer(state)
                state.status = "completed"
            case "retrieve":
                state.evidence = self._retrieve(state.query)
                state.stage = "answer"
            case "answer":
                if state.task != "direct" and not state.evidence:
                    state.answer = Answer(text="Insufficient evidence to answer.", abstained=True)
                else:
                    state.answer = self._answer(state)
                state.stage = "verify" if state.task != "direct" else "done"
                if state.task == "direct":
                    state.status = "completed"
            case "verify":
                if not evidence_valid(state.answer, state.evidence):
                    state.answer = Answer(text="Unable to verify citations against retrieved evidence.", abstained=True)
                if state.task == "action" and not state.answer.abstained:
                    state.stage, state.status = "action", "awaiting_approval"
                else:
                    state.stage, state.status = "done", "completed"
            case "action":
                if not state.approved or not state.answer or state.answer.abstained:
                    raise ValueError("action not approved or evidence missing")
                state.stage, state.status = "done", "completed"
            case _:
                raise ValueError("unknown stage")
