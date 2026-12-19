"""Deterministic synthetic backend for the reproducible, offline evaluation."""
from durable.engine import Evidence

PASSAGE = "SQLite commits transactions atomically."
DOC = {"id": "sqlite", "source": "synthetic handbook", "text": PASSAGE}


class FixtureBackend:
    def __init__(self, fault="none"):
        self.fault = fault
        self.retrieval_calls = 0
        self.generation_calls = 0

    def retrieve(self, query: str) -> list[dict]:
        self.retrieval_calls += 1
        if self.fault == "unavailable":
            raise ConnectionError("fixture offline")
        if self.fault == "empty":
            return []
        return [DOC]

    def answer(self, query: str, evidence: list[Evidence], task: str) -> dict:
        self.generation_calls += 1
        if self.fault == "timeout" and self.generation_calls == 1:
            raise TimeoutError("injected")
        if self.fault == "malformed" and self.generation_calls == 1:
            return {"text": 123}
        if task == "direct":
            return {"text": "Draft an outline.", "citations": []}
        if not evidence:
            return {"text": "Insufficient evidence to answer.", "abstained": True}
        return {"text": PASSAGE, "citations": [{
            "evidence_id": "missing" if self.fault == "bad_citation" else "sqlite",
            "quote": PASSAGE,
        }]}
