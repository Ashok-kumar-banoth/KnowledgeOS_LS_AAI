"""Offline repeatable restart and approval demo with a compact trace viewer."""
import argparse
import tempfile
from pathlib import Path

from durable.engine import Engine
from durable.fixtures import FixtureBackend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = args.db or Path(tmp) / "runs.sqlite"
        engine = Engine(path, FixtureBackend())
        run = engine.create("Save a SQLite note", task="action")
        print("Checkpoint:", engine.resume(run.run_id, max_steps=2).stage)
        engine = Engine(path, FixtureBackend("timeout"))
        print("After restart:", engine.resume(run.run_id).status)
        print("Approved:", engine.decide(run.run_id, True).approved)
        print("Final:", engine.resume(run.run_id).status)
        for row in engine.trace(run.run_id):
            print(f"{row['seq']:3} {row['stage']:12} {row['event']:16} {row['detail'] or ''}")


if __name__ == "__main__":
    main()
