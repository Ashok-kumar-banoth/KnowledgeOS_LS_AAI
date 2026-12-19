from contextlib import closing
import sqlite3
import tempfile
import unittest
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

from durable.api import router, get_engine
from durable.engine import Engine, Conflict, evidence_valid, Answer
from durable.fixtures import FixtureBackend
from durable.adapters import KnowledgeBackend
from unittest.mock import Mock


class DurableTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name) / "runs.sqlite"
        self.backend = FixtureBackend()
        self.engine = Engine(self.path, self.backend)

    def test_restart_skips_completed_retrieval(self):
        run = self.engine.create("What is SQLite?")
        saved = self.engine.resume(run.run_id, max_steps=2)
        self.assertEqual(saved.stage, "answer")
        restarted_backend = FixtureBackend()
        restarted = Engine(self.path, restarted_backend)
        end = restarted.resume(run.run_id)
        self.assertEqual(end.status, "completed")
        self.assertEqual(restarted_backend.retrieval_calls, 0)
        self.assertTrue(evidence_valid(end.answer, end.evidence))

    def test_direct_skips_retrieval(self):
        run = self.engine.create("Brainstorm test cases")
        end = self.engine.resume(run.run_id)
        self.assertEqual(end.status, "completed")
        self.assertEqual(self.backend.retrieval_calls, 0)
        self.assertEqual(end.attempts, 2)

    def test_action_approval_idempotent(self):
        run = self.engine.create("Save a SQLite note", task="action")
        end = self.engine.resume(run.run_id)
        self.assertEqual(end.status, "awaiting_approval")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM notes").fetchone()[0], 0)
        self.engine.decide(run.run_id, True)
        end = Engine(self.path, FixtureBackend()).resume(run.run_id)
        self.assertEqual(end.note_id, run.run_id)
        self.assertEqual(self.engine.resume(run.run_id), end)
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM notes").fetchone()[0], 1)

    def test_rejected_action_never_writes(self):
        run = self.engine.create("save", task="action")
        self.engine.resume(run.run_id)
        self.engine.decide(run.run_id, False)
        self.assertEqual(self.engine.resume(run.run_id).status, "rejected")
        with closing(sqlite3.connect(self.path)) as db:
            self.assertEqual(db.execute("SELECT COUNT(*) FROM notes").fetchone()[0], 0)

    def test_early_approval_rejected(self):
        run = self.engine.create("save", task="action")
        with self.assertRaises(Conflict):
            self.engine.decide(run.run_id, True)

    def test_fault_retries_preserve_evidence(self):
        for fault in ("timeout", "malformed"):
            with self.subTest(fault=fault):
                backend = FixtureBackend(fault)
                engine = Engine(self.path, backend)
                run = engine.create("What is SQLite?")
                end = engine.resume(run.run_id)
                self.assertEqual(end.status, "completed")
                self.assertEqual(backend.retrieval_calls, 1)
                self.assertEqual(backend.generation_calls, 2)
                self.assertIn("retry", [e["event"] for e in engine.trace(run.run_id)])

    def test_unavailable_retrieval_exhausts_attempts(self):
        engine = Engine(self.path, FixtureBackend("unavailable"))
        run = engine.create("What is SQLite?")
        end = engine.resume(run.run_id)
        self.assertEqual(end.status, "failed")
        self.assertEqual(end.attempts, 4)

    def test_budget(self):
        run = self.engine.create("What is SQLite?", budget=1)
        end = self.engine.resume(run.run_id)
        self.assertEqual(end.status, "failed")
        self.assertEqual(end.attempts, 1)
        self.assertEqual(self.backend.retrieval_calls, 0)

    def test_bad_citation_abstains_and_blocks_action(self):
        engine = Engine(self.path, FixtureBackend("bad_citation"))
        run = engine.create("save", task="action")
        end = engine.resume(run.run_id)
        self.assertTrue(end.answer.abstained)
        self.assertEqual(end.status, "completed")
        self.assertIsNone(end.note_id)

    def test_empty_evidence_abstains_without_generation(self):
        backend = FixtureBackend("empty")
        engine = Engine(self.path, backend)
        end = engine.resume(engine.create("What is SQLite?").run_id)
        self.assertTrue(end.answer.abstained)
        self.assertEqual(backend.generation_calls, 0)

    def test_crash_recovery_reserves_budget(self):
        time = [100.]
        engine = Engine(self.path, self.backend, clock=lambda: time[0], lease_seconds=10)
        run = engine.create("What is SQLite?")
        # Simulate loss of process after reservation, before committing output.
        class Crash(BaseException):
            pass
        engine._execute = Mock(side_effect=Crash())
        with self.assertRaises(Crash):
            engine.step(run.run_id)
        restarted = Engine(self.path, self.backend, clock=lambda: time[0], lease_seconds=10)
        with self.assertRaises(Conflict):
            restarted.step(run.run_id)
        time[0] += 11
        end = restarted.resume(run.run_id)
        self.assertEqual(end.status, "completed")
        self.assertEqual(end.attempts, 5)
        self.assertIn("lease_expired", [e["event"] for e in restarted.trace(run.run_id)])

    def test_stale_worker_cannot_commit(self):
        time = [100.]
        engine = Engine(self.path, self.backend, clock=lambda: time[0], lease_seconds=10)
        run = engine.create("What is SQLite?")
        execute = engine._execute
        def replace(state):
            time[0] += 11
            Engine(self.path, self.backend, clock=lambda: time[0]).step(run.run_id)
            execute(state)
        engine._execute = replace
        with self.assertRaises(Conflict):
            engine.step(run.run_id)
        self.assertEqual(engine.get(run.run_id).stage, "retrieve")

    def test_strict_evidence_quote(self):
        answer = Answer(text="Claim", citations=[{"evidence_id": "id", "quote": "wrong"}])
        self.assertFalse(evidence_valid(answer, []))

    def test_api_roundtrip(self):
        app = FastAPI()
        app.include_router(router)
        app.dependency_overrides[get_engine] = lambda: self.engine
        client = TestClient(app)
        response = client.post("/runs", json={"query": "save", "task": "action"})
        self.assertEqual(response.status_code, 201)
        run_id = response.json()["run_id"]
        self.assertEqual(client.post(f"/runs/{run_id}/approval", json={"approve": True}).status_code, 409)
        self.assertEqual(client.post(f"/runs/{run_id}/resume").json()["status"], "awaiting_approval")
        self.assertEqual(client.post(f"/runs/{run_id}/approval", json={"approve": True}).status_code, 200)
        self.assertEqual(client.post(f"/runs/{run_id}/resume").json()["note_id"], run_id)
        self.assertEqual(client.get(f"/runs/{run_id}").json()["status"], "completed")
        self.assertTrue(client.get(f"/runs/{run_id}/trace").json())
        self.assertEqual(client.get("/runs/missing").status_code, 404)

    def test_existing_agent_adapter(self):
        retrieval, llm = Mock(), Mock()
        retrieval.run.return_value = {"documents": [Mock(page_content="Atomic commits", metadata={"source_file": "manual"})]}
        llm.generate_structured.return_value = Answer(text="Atomic commits")
        adapter = KnowledgeBackend(retrieval, llm)
        evidence = adapter.retrieve("query")
        self.assertEqual(evidence[0]["source"], "manual")
        self.assertEqual(adapter.answer("query", [], "direct")["text"], "Atomic commits")


if __name__ == "__main__":
    unittest.main()
