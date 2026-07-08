"""SQLite storage for evaluation results."""

import json
import logging
from pathlib import Path
from typing import Any

import sqlite3

from evaluation.schemas import EvaluationResult

logger = logging.getLogger(__name__)


class EvaluationStorage:
    """SQLite-backed storage for evaluation results."""

    def __init__(self, db_path: str = "./data/processed/evaluation.db"):
        """Initialize storage and create table if needed.

        Args:
            db_path: Path to SQLite database file.
        """
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        try:
            self._init_db()
            logger.info(f"EvaluationStorage: initialized at {self.db_path}")
        except Exception as exc:
            logger.error(f"EvaluationStorage: initialization failed: {exc}")
            raise

    def _init_db(self) -> None:
        """Create evaluation_results table if it doesn't exist."""
        with sqlite3.connect(str(self.db_path)) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS evaluation_results (
                    id TEXT PRIMARY KEY,
                    query TEXT NOT NULL,
                    response_score REAL NOT NULL,
                    retrieval_score REAL NOT NULL,
                    hallucination_score REAL NOT NULL,
                    agent_score REAL NOT NULL,
                    overall_score REAL NOT NULL,
                    timestamp TEXT NOT NULL,
                    metadata TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def save_result(self, result: EvaluationResult) -> bool:
        """Save evaluation result to database.

        Args:
            result: EvaluationResult to persist.

        Returns:
            True if successful, False otherwise.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute(
                    """
                    INSERT INTO evaluation_results
                    (id, query, response_score, retrieval_score, hallucination_score,
                     agent_score, overall_score, timestamp, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        result.id,
                        result.query,
                        result.response_score,
                        result.retrieval_score,
                        result.hallucination_score,
                        result.agent_score,
                        result.overall_score,
                        result.timestamp.isoformat(),
                        json.dumps(result.metadata),
                    ),
                )
                conn.commit()
            return True

        except Exception as exc:
            logger.error(f"EvaluationStorage: save_result failed: {exc}")
            return False

    def get_result(self, result_id: str) -> EvaluationResult | None:
        """Retrieve evaluation result by ID.

        Args:
            result_id: ID of result to retrieve.

        Returns:
            EvaluationResult or None if not found.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    "SELECT * FROM evaluation_results WHERE id = ?",
                    (result_id,),
                )
                row = cursor.fetchone()

                if not row:
                    return None

                return self._row_to_result(dict(row))

        except Exception as exc:
            logger.error(f"EvaluationStorage: get_result failed: {exc}")
            return None

    def get_results(
        self, limit: int = 100, offset: int = 0
    ) -> list[EvaluationResult]:
        """Retrieve multiple evaluation results.

        Args:
            limit: Maximum number of results to retrieve.
            offset: Number of results to skip.

        Returns:
            List of EvaluationResults.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row
                cursor = conn.execute(
                    """
                    SELECT * FROM evaluation_results
                    ORDER BY timestamp DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                )
                rows = cursor.fetchall()

                return [self._row_to_result(dict(row)) for row in rows]

        except Exception as exc:
            logger.error(f"EvaluationStorage: get_results failed: {exc}")
            return []

    def search_results(
        self, query_pattern: str | None = None, limit: int = 100
    ) -> list[EvaluationResult]:
        """Search evaluation results by query pattern.

        Args:
            query_pattern: SQL LIKE pattern to match queries.
            limit: Maximum number of results.

        Returns:
            List of matching EvaluationResults.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.row_factory = sqlite3.Row

                if query_pattern:
                    cursor = conn.execute(
                        """
                        SELECT * FROM evaluation_results
                        WHERE query LIKE ?
                        ORDER BY timestamp DESC
                        LIMIT ?
                        """,
                        (f"%{query_pattern}%", limit),
                    )
                else:
                    cursor = conn.execute(
                        """
                        SELECT * FROM evaluation_results
                        ORDER BY timestamp DESC
                        LIMIT ?
                        """,
                        (limit,),
                    )

                rows = cursor.fetchall()
                return [self._row_to_result(dict(row)) for row in rows]

        except Exception as exc:
            logger.error(f"EvaluationStorage: search_results failed: {exc}")
            return []

    def get_statistics(self) -> dict[str, Any]:
        """Compute aggregate statistics over all evaluations.

        Returns:
            Dictionary with count, averages, min/max scores.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                cursor = conn.execute(
                    """
                    SELECT
                        COUNT(*) as count,
                        AVG(response_score) as avg_response,
                        AVG(retrieval_score) as avg_retrieval,
                        AVG(hallucination_score) as avg_hallucination,
                        AVG(agent_score) as avg_agent,
                        AVG(overall_score) as avg_overall,
                        MIN(overall_score) as min_overall,
                        MAX(overall_score) as max_overall
                    FROM evaluation_results
                    """
                )
                row = cursor.fetchone()

                if not row:
                    return {
                        "count": 0,
                        "avg_response": 0.0,
                        "avg_retrieval": 0.0,
                        "avg_hallucination": 0.0,
                        "avg_agent": 0.0,
                        "avg_overall": 0.0,
                        "min_overall": 0.0,
                        "max_overall": 0.0,
                    }

                return {
                    "count": row[0] or 0,
                    "avg_response": float(row[1] or 0.0),
                    "avg_retrieval": float(row[2] or 0.0),
                    "avg_hallucination": float(row[3] or 0.0),
                    "avg_agent": float(row[4] or 0.0),
                    "avg_overall": float(row[5] or 0.0),
                    "min_overall": float(row[6] or 0.0),
                    "max_overall": float(row[7] or 0.0),
                }

        except Exception as exc:
            logger.error(f"EvaluationStorage: get_statistics failed: {exc}")
            return {}

    def delete_result(self, result_id: str) -> bool:
        """Delete evaluation result by ID.

        Args:
            result_id: ID of result to delete.

        Returns:
            True if successful, False otherwise.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                cursor = conn.execute(
                    "DELETE FROM evaluation_results WHERE id = ?",
                    (result_id,),
                )
                conn.commit()
                return cursor.rowcount > 0

        except Exception as exc:
            logger.error(f"EvaluationStorage: delete_result failed: {exc}")
            return False

    def clear_all(self) -> bool:
        """Clear all evaluation results (use with caution).

        Returns:
            True if successful, False otherwise.
        """
        try:
            with sqlite3.connect(str(self.db_path)) as conn:
                conn.execute("DELETE FROM evaluation_results")
                conn.commit()
            return True

        except Exception as exc:
            logger.error(f"EvaluationStorage: clear_all failed: {exc}")
            return False

    @staticmethod
    def _row_to_result(row: dict[str, Any]) -> EvaluationResult:
        """Convert database row to EvaluationResult.

        Args:
            row: Dictionary from sqlite3.Row.

        Returns:
            EvaluationResult instance.
        """
        from datetime import datetime

        return EvaluationResult(
            id=row["id"],
            query=row["query"],
            response_score=row["response_score"],
            retrieval_score=row["retrieval_score"],
            hallucination_score=row["hallucination_score"],
            agent_score=row["agent_score"],
            overall_score=row["overall_score"],
            timestamp=datetime.fromisoformat(row["timestamp"]),
            metadata=json.loads(row["metadata"]),
        )
