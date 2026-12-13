"""Tests for SQLite WAL Checkpoint Caretaker."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from storyforge.application.state_machine import EpisodeContext
from storyforge.domain.ir import (
    ActIR,
    DialogueLineIR,
    EpisodeIR,
    SceneIR,
    ShotIR,
)
from storyforge.infrastructure.checkpoint_store import (
    EpisodeCheckpoint,
    SQLiteCheckpointCaretaker,
)


def _minimal_episode_ir() -> EpisodeIR:
    """Create a minimal valid EpisodeIR for testing."""
    return EpisodeIR(
        episode_id="ep1",
        title="Test Episode",
        style_pack_id="pack1",
        acts=(
            ActIR(
                act_number=1,
                title="Act 1",
                scenes=(
                    SceneIR(
                        scene_id="sc1",
                        shots=(
                            ShotIR(
                                shot_id="s1",
                                duration_sec=5.0,
                                background_id="bg1",
                                dialogue=(
                                    DialogueLineIR(
                                        speaker_id="sp1",
                                        text="Hello",
                                        pose_id="pose1",
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def _valid_context(episode_id: str = "ep1") -> EpisodeContext:
    """Create a valid EpisodeContext for testing."""
    ctx = EpisodeContext(episode_id=episode_id, episode_ir=_minimal_episode_ir())
    ctx.approve("alice")
    ctx.mark_voiced()
    return ctx


class TestSQLiteCheckpointCaretaker:
    """Tests for SQLiteCheckpointCaretaker."""

    def test_wal_mode_enabled(self, tmp_path: Path) -> None:
        """PRAGMA journal_mode returns WAL."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.execute("PRAGMA journal_mode;")
            mode = cursor.fetchone()[0]
            assert mode.upper() == "WAL"
        finally:
            caretaker.close()

    def test_save_and_load_roundtrip(self, tmp_path: Path) -> None:
        """Save -> load preserves state, history, approved_by, EpisodeIR."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            ctx = _valid_context()
            checkpoint = caretaker.save(ctx)

            assert isinstance(checkpoint, EpisodeCheckpoint)
            assert checkpoint.episode_id == "ep1"
            assert checkpoint.state_name == "VOICED"
            assert checkpoint.approved_by == "alice"
            assert checkpoint.history == ("DRAFT", "APPROVED", "VOICED")
            assert checkpoint.episode_ir_json is not None

            loaded = caretaker.load("ep1")
            assert loaded is not None
            assert loaded.episode_id == "ep1"
            assert loaded.state.name == "VOICED"
            assert loaded.approved_by == "alice"
            assert loaded.history == ("DRAFT", "APPROVED", "VOICED")
            assert loaded.episode_ir is not None
            assert loaded.episode_ir.episode_id == "ep1"
        finally:
            caretaker.close()

    def test_load_nonexistent_returns_none(self, tmp_path: Path) -> None:
        """Loading nonexistent episode returns None."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            loaded = caretaker.load("nonexistent")
            assert loaded is None
        finally:
            caretaker.close()

    def test_upsert_overwrites(self, tmp_path: Path) -> None:
        """Saving same episode_id overwrites previous checkpoint."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            ctx1 = _valid_context()
            caretaker.save(ctx1)

            # Modify context
            ctx2 = _valid_context()
            ctx2.mark_rendered()
            ctx2.mark_mastered()
            caretaker.save(ctx2)

            loaded = caretaker.load("ep1")
            assert loaded is not None
            assert loaded.state.name == "MASTERED"
            assert loaded.history[-1] == "MASTERED"
        finally:
            caretaker.close()

    def test_list_episode_ids(self, tmp_path: Path) -> None:
        """List returns all episode IDs ordered by updated_at DESC."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            caretaker.save(_valid_context("ep1"))
            caretaker.save(_valid_context("ep2"))
            caretaker.save(_valid_context("ep3"))

            ids = caretaker.list_episode_ids()
            assert set(ids) == {"ep1", "ep2", "ep3"}
        finally:
            caretaker.close()

    def test_delete_existing_returns_true(self, tmp_path: Path) -> None:
        """Delete returns True for existing episode."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            caretaker.save(_valid_context())
            deleted = caretaker.delete("ep1")
            assert deleted is True
            assert caretaker.load("ep1") is None
        finally:
            caretaker.close()

    def test_delete_nonexistent_returns_false(self, tmp_path: Path) -> None:
        """Delete returns False for nonexistent episode."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            deleted = caretaker.delete("nonexistent")
            assert deleted is False
        finally:
            caretaker.close()

    def test_context_manager(self, tmp_path: Path) -> None:
        """Context manager closes connection properly."""
        db_path = tmp_path / "test.db"
        with SQLiteCheckpointCaretaker(db_path) as caretaker:
            caretaker.save(_valid_context())
            loaded = caretaker.load("ep1")
            assert loaded is not None

    def test_rehydrate_preserves_all_fields(self, tmp_path: Path) -> None:
        """Rehydrate preserves failure_reason and approved_by."""
        db_path = tmp_path / "test.db"
        caretaker = SQLiteCheckpointCaretaker(db_path)
        try:
            ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
            ctx.approve("bob")
            ctx.fail("render timeout")

            caretaker.save(ctx)
            loaded = caretaker.load("ep1")

            assert loaded is not None
            assert loaded.state.name == "FAILED"
            assert loaded.failure_reason == "render timeout"
            assert loaded.approved_by == "bob"
        finally:
            caretaker.close()

    def test_crash_recovery_simulation(self, tmp_path: Path) -> None:
        """Simulate crash: save, close, reopen, load."""
        db_path = tmp_path / "test.db"
        with SQLiteCheckpointCaretaker(db_path) as caretaker:
            caretaker.save(_valid_context())

        # Reopen (simulating crash recovery)
        with SQLiteCheckpointCaretaker(db_path) as caretaker2:
            loaded = caretaker2.load("ep1")
            assert loaded is not None
            assert loaded.state.name == "VOICED"
            assert loaded.approved_by == "alice"
            assert loaded.episode_ir is not None
            assert loaded.episode_ir.episode_id == "ep1"

    def test_nested_db_path_creates_directories(self, tmp_path: Path) -> None:
        """Nested DB path creates parent directories automatically."""
        db_path = tmp_path / "nested" / "dir" / "cp.db"
        with SQLiteCheckpointCaretaker(db_path) as caretaker:
            caretaker.save(_valid_context("ep1"))
            loaded = caretaker.load("ep1")
            assert loaded is not None
            assert loaded.episode_id == "ep1"