"""SQLite WAL Checkpoint Caretaker - Memento pattern for EpisodeContext persistence."""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from storyforge.application.state_machine import EpisodeContext
from storyforge.domain.ir import EpisodeIR


@dataclass(frozen=True, slots=True)
class EpisodeCheckpoint:
    """Immutable checkpoint snapshot for an episode."""
    episode_id: str
    state_name: str
    episode_ir_json: str | None
    history: tuple[str, ...]
    approved_by: str | None
    failure_reason: str | None
    updated_at: str


class SQLiteCheckpointCaretaker:
    """Manages EpisodeContext persistence with SQLite WAL mode."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self) -> None:
        """Initialize database with WAL mode and schema."""
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS episode_checkpoints (
                episode_id TEXT PRIMARY KEY,
                state_name TEXT NOT NULL,
                episode_ir_json TEXT,
                history TEXT NOT NULL,
                approved_by TEXT,
                failure_reason TEXT,
                updated_at TEXT NOT NULL
            )
            """
        )
        self._conn.commit()

    def _serialize_ir(self, episode_ir: EpisodeIR | None) -> str | None:
        """Serialize EpisodeIR to JSON string."""
        if episode_ir is None:
            return None
        return episode_ir.model_dump_json()

    def _deserialize_ir(self, json_str: str | None) -> EpisodeIR | None:
        """Deserialize EpisodeIR from JSON string."""
        if json_str is None:
            return None
        return EpisodeIR.model_validate_json(json_str)

    def save(self, context: EpisodeContext) -> EpisodeCheckpoint:
        """Save (upsert) EpisodeContext snapshot atomically."""
        if self._conn is None:
            raise RuntimeError("Database connection not initialized")

        checkpoint = EpisodeCheckpoint(
            episode_id=context.episode_id,
            state_name=context.state.name,
            episode_ir_json=self._serialize_ir(context.episode_ir),
            history=context.history,
            approved_by=context.approved_by,
            failure_reason=context.failure_reason,
            updated_at=datetime.now(UTC).isoformat(),
        )

        self._conn.execute(
            """
            INSERT INTO episode_checkpoints
            (episode_id, state_name, episode_ir_json, history,
             approved_by, failure_reason, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(episode_id) DO UPDATE SET
                state_name=excluded.state_name,
                episode_ir_json=excluded.episode_ir_json,
                history=excluded.history,
                approved_by=excluded.approved_by,
                failure_reason=excluded.failure_reason,
                updated_at=excluded.updated_at
            """,
            (
                checkpoint.episode_id,
                checkpoint.state_name,
                checkpoint.episode_ir_json,
                json.dumps(list(checkpoint.history)),
                checkpoint.approved_by,
                checkpoint.failure_reason,
                checkpoint.updated_at,
            ),
        )
        self._conn.commit()
        return checkpoint

    def load(self, episode_id: str) -> EpisodeContext | None:
        """Load and rehydrate EpisodeContext from checkpoint."""
        if self._conn is None:
            raise RuntimeError("Database connection not initialized")

        cursor = self._conn.execute(
            "SELECT episode_id, state_name, episode_ir_json, history, "
            "approved_by, failure_reason, updated_at "
            "FROM episode_checkpoints WHERE episode_id = ?",
            (episode_id,),
        )
        row = cursor.fetchone()
        if row is None:
            return None

        _, state_name, episode_ir_json, history_json, approved_by, failure_reason, _ = row
        episode_ir = self._deserialize_ir(episode_ir_json)
        history = tuple(json.loads(history_json))

        return EpisodeContext.rehydrate(
            episode_id=episode_id,
            state_name=state_name,
            episode_ir=episode_ir,
            history=history,
            approved_by=approved_by,
            failure_reason=failure_reason,
        )

    def list_episode_ids(self) -> list[str]:
        """List all episode IDs with checkpoints."""
        if self._conn is None:
            raise RuntimeError("Database connection not initialized")

        cursor = self._conn.execute(
            "SELECT episode_id FROM episode_checkpoints ORDER BY updated_at DESC"
        )
        return [row[0] for row in cursor.fetchall()]

    def list_summaries(self) -> list[dict[str, object]]:
        """List checkpoint summaries ordered by most recent update."""
        if self._conn is None:
            raise RuntimeError("Database connection not initialized")

        cursor = self._conn.execute(
            "SELECT episode_id, state_name, approved_by, failure_reason, "
            "episode_ir_json IS NOT NULL AS has_ir, updated_at "
            "FROM episode_checkpoints ORDER BY updated_at DESC"
        )
        return [
            {
                "episode_id": str(row[0]),
                "state": str(row[1]),
                "approved_by": row[2],
                "failure_reason": row[3],
                "has_ir": bool(row[4]),
                "updated_at": str(row[5]),
            }
            for row in cursor.fetchall()
        ]

    def delete(self, episode_id: str) -> bool:
        """Delete checkpoint for episode_id. Returns True if deleted."""
        if self._conn is None:
            raise RuntimeError("Database connection not initialized")

        cursor = self._conn.execute(
            "DELETE FROM episode_checkpoints WHERE episode_id = ?",
            (episode_id,),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close database connection."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> SQLiteCheckpointCaretaker:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object | None,
    ) -> None:
        self.close()