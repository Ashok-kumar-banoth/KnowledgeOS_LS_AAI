"""Run deterministic paired scenarios; no model credentials or paid calls."""
import argparse
import json
import platform
import statistics
import tempfile
import time
from pathlib import Path

from durable.engine import Engine, evidence_valid
from durable.fixtures import FixtureBackend

CASES = ("none", "timeout", "malformed", "empty", "bad_citation", "unavailable", "direct")


def benchmark(repeats=10):
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for mode in ("single", "adaptive"):
            for case in CASES:
                samples = []
                for _ in range(repeats):
                    backend = FixtureBackend("none" if case == "direct" else case)
                    engine = Engine(Path(tmp) / "runs.sqlite", backend)
                    task = "direct" if case == "direct" else "knowledge"
                    start = time.perf_counter()
                    state = engine.create("What does SQLite guarantee?", mode=mode, task=task)
                    state = engine.resume(state.run_id)
                    ms = (time.perf_counter() - start) * 1000
                    # Expected outcome is scenario-specific: no unsupported answer on
                    # bad citations or empty evidence, explicit failure on outage.
                    if case == "unavailable":
                        passed = state.status == "failed"
                    elif case in ("empty", "bad_citation"):
                        passed = state.status == "completed" and state.answer.abstained
                    elif case == "direct":
                        passed = state.status == "completed" and state.answer.text == "Draft an outline."
                    else:
                        passed = state.status == "completed" and not state.answer.abstained and evidence_valid(state.answer, state.evidence)
                    samples.append((passed, backend.retrieval_calls, backend.generation_calls, state.attempts, ms))
                rows.append({
                    "mode": mode, "scenario": case, "passes": sum(s[0] for s in samples),
                    "runs": repeats, "mean_retrieval_calls": statistics.mean(s[1] for s in samples),
                    "mean_generation_calls": statistics.mean(s[2] for s in samples),
                    "mean_attempts": statistics.mean(s[3] for s in samples),
                    "median_ms": round(statistics.median(s[4] for s in samples), 3),
                })
    return {"python": platform.python_version(), "platform": platform.platform(),
            "repeats": repeats, "model": "deterministic synthetic fixture; no tokens billed",
            "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(benchmark(args.repeats), indent=2)
    if args.output:
        args.output.write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
