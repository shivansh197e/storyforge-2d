"""Tests for Story Pipeline (Stages 1-3 with HITL Gate)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from storyforge.application.state_machine import EpisodeContext
from storyforge.application.story_pipeline import (
    CompiledEpisodeResult,
    DraftScriptResult,
    StoryPipeline,
    ValidationError,
)
from storyforge.application.validators import ValidationIssue, ValidationResult
from storyforge.domain.errors import InvalidStateTransitionError
from storyforge.domain.ir import EpisodeIR
from storyforge.domain.protocols import ILLMProvider
from storyforge.infrastructure.checkpoint_store import SQLiteCheckpointCaretaker


@dataclass(frozen=False, slots=True)
class MockLLMResponse:
    """Mock response for ILLMProvider methods."""
    format_story_to_script: str = "Formatted script output"
    compile_script_to_ir: dict[str, Any] | None = None


class FakeLLMProvider(ILLMProvider):
    """Fake ILLMProvider for unit testing."""

    def __init__(self, responses: MockLLMResponse | None = None) -> None:
        self.responses = responses or MockLLMResponse()
        self.format_calls: list[tuple[str, int]] = []
        self.compile_calls: list[tuple[str, str]] = []

    def format_story_to_script(self, raw_story: str, *, target_minutes: int = 15) -> str:
        self.format_calls.append((raw_story, target_minutes))
        return self.responses.format_story_to_script

    def compile_script_to_ir(
        self, approved_script: str, *, style_pack_id: str
    ) -> dict[str, object]:
        self.compile_calls.append((approved_script, style_pack_id))
        return self.responses.compile_script_to_ir or {}


class FakeCheckpointStore:
    """Fake ICheckpointStore for unit testing."""

    def __init__(self) -> None:
        self.saved: list[EpisodeContext] = []
        self.loaded: dict[str, EpisodeContext] = {}

    def save(self, context: EpisodeContext) -> object:
        self.saved.append(context)
        return MagicMock()

    def load(self, episode_id: str) -> EpisodeContext | None:
        return self.loaded.get(episode_id)


class FakeValidator:
    """Fake IValidator for unit testing."""

    def __init__(self, result: ValidationResult | None = None) -> None:
        self.result = result or ValidationResult(is_valid=True, issues=())
        self.calls: list[EpisodeIR] = []

    def __call__(self, episode: EpisodeIR) -> ValidationResult:
        self.calls.append(episode)
        return self.result


def _valid_episode_ir() -> EpisodeIR:
    """Create a minimal valid EpisodeIR for testing."""
    return EpisodeIR(
        episode_id="ep1",
        title="Test Episode",
        style_pack_id="pack1",
        acts=(
            {
                "act_number": 1,
                "title": "Act 1",
                "scenes": (
                    {
                        "scene_id": "sc1",
                        "shots": (
                            {
                                "shot_id": "s1",
                                "duration_sec": 5.0,
                                "background_id": "bg1",
                                "dialogue": (),
                                "camera": {
                                    "pan_x": 0.0,
                                    "pan_y": 0.0,
                                    "zoom_start": 1.0,
                                    "zoom_end": 1.0,
                                },
                                "overlays": (),
                                "sfx_id": None,
                            },
                        ),
                    },
                ),
            },
        ),
    )


class TestStoryPipeline:
    """Tests for StoryPipeline orchestration."""

    def test_stage1_draft_script_happy_path(self) -> None:
        """Stage 1: draft_script returns DraftScriptResult with DRAFT state."""
        llm = FakeLLMProvider()
        pipeline = StoryPipeline(llm=llm)

        result = pipeline.draft_script("ep1", "Once upon a time...", target_minutes=10)

        assert isinstance(result, DraftScriptResult)
        assert result.episode_id == "ep1"
        assert result.raw_story == "Once upon a time..."
        assert result.formatted_script == "Formatted script output"
        assert result.state_name == "DRAFT"
        assert len(llm.format_calls) == 1
        assert llm.format_calls[0] == ("Once upon a time...", 10)

    def test_stage1_draft_script_blank_episode_id_raises(self) -> None:
        """Stage 1: blank episode_id raises ValidationError."""
        llm = FakeLLMProvider()
        pipeline = StoryPipeline(llm=llm)

        with pytest.raises(ValidationError, match="episode_id cannot be blank"):
            pipeline.draft_script("", "story")

    def test_stage1_draft_script_blank_raw_story_raises(self) -> None:
        """Stage 1: blank raw_story raises ValidationError."""
        llm = FakeLLMProvider()
        pipeline = StoryPipeline(llm=llm)

        with pytest.raises(ValidationError, match="raw_story cannot be blank"):
            pipeline.draft_script("ep1", "")

    def test_stage1_draft_script_saves_checkpoint(self) -> None:
        """Stage 1: saves checkpoint if store provided."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store)

        pipeline.draft_script("ep1", "story")

        assert len(store.saved) == 1
        assert store.saved[0].episode_id == "ep1"
        assert store.saved[0].state.name == "DRAFT"

    def test_stage2_approve_script_happy_path(self) -> None:
        """Stage 2: approve_script moves DRAFT -> APPROVED and preserves edits."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store)

        context = EpisodeContext(episode_id="ep1")
        edited = "Human-edited script with changes."

        result = pipeline.approve_script(context, approver="alice", edited_script=edited)

        assert result == "Human-edited script with changes."
        assert context.state.name == "APPROVED"
        assert context.approved_by == "alice"
        assert len(store.saved) == 1

    def test_stage2_approve_script_blank_edited_raises(self) -> None:
        """Stage 2: blank edited_script raises ValidationError."""
        llm = FakeLLMProvider()
        pipeline = StoryPipeline(llm=llm)

        context = EpisodeContext(episode_id="ep1")

        with pytest.raises(ValidationError, match="edited_script cannot be blank"):
            pipeline.approve_script(context, approver="alice", edited_script="")

    def test_stage2_approve_script_wrong_state_raises(self) -> None:
        """Stage 2: approve_script from non-DRAFT raises InvalidStateTransitionError."""
        llm = FakeLLMProvider()
        pipeline = StoryPipeline(llm=llm)

        context = EpisodeContext(episode_id="ep1")
        context.approve("alice")  # Move to APPROVED
        context.mark_voiced()     # Move to VOICED

        with pytest.raises(InvalidStateTransitionError):
            pipeline.approve_script(context, approver="bob", edited_script="edited")

    def test_stage2_approve_script_saves_checkpoint(self) -> None:
        """Stage 2: saves checkpoint if store provided."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store)

        context = EpisodeContext(episode_id="ep1")
        pipeline.approve_script(context, approver="alice", edited_script="edited")

        assert len(store.saved) == 1
        assert store.saved[0].state.name == "APPROVED"

    def test_stage3_compile_to_ir_happy_path(self) -> None:
        """Stage 3: compile_to_ir returns CompiledEpisodeResult with valid IR."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        validator = FakeValidator()
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store, validator=validator)

        context = EpisodeContext(episode_id="ep1")
        context.approve("alice")
        ir = _valid_episode_ir()
        llm.responses.compile_script_to_ir = ir.model_dump()

        result = pipeline.compile_to_ir(context, "Approved script", style_pack_id="pack1")

        assert isinstance(result, CompiledEpisodeResult)
        assert result.episode_id == "ep1"
        assert result.episode_ir == ir
        assert result.validation.is_valid is True
        assert result.state_name == "APPROVED"
        assert context.episode_ir == ir
        assert len(validator.calls) == 1
        assert len(store.saved) == 1

    def test_stage3_compile_to_ir_enforces_hitl_gate(self) -> None:
        """Stage 3: compile_to_ir from DRAFT raises InvalidStateTransitionError."""
        llm = FakeLLMProvider()
        pipeline = StoryPipeline(llm=llm)

        context = EpisodeContext(episode_id="ep1")  # Still in DRAFT

        with pytest.raises(InvalidStateTransitionError, match="Cannot compile unapproved script"):
            pipeline.compile_to_ir(context, "Approved script", style_pack_id="pack1")

    def test_stage3_compile_to_ir_validation_failure_marks_failed(self) -> None:
        """Stage 3: validation failure marks context FAILED and raises ValidationError."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        # Validator that returns invalid result
        validation = ValidationResult(is_valid=False, issues=(
            ValidationIssue("DURATION_OUT_OF_RANGE", "Duration too long", "error", "ep.duration"),
        ))
        validator = FakeValidator(validation)
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store, validator=validator)

        context = EpisodeContext(episode_id="ep1")
        context.approve("alice")
        ir = _valid_episode_ir()
        llm.responses.compile_script_to_ir = ir.model_dump()

        with pytest.raises(
            ValidationError,
            match="EpisodeIR validation failed: Duration too long",
        ):
            pipeline.compile_to_ir(context, "Approved script", style_pack_id="pack1")

        assert context.state.name == "FAILED"
        assert context.failure_reason is not None
        assert len(store.saved) == 1  # Checkpoint saved after fail

    def test_stage3_compile_to_ir_saves_checkpoint(self) -> None:
        """Stage 3: saves checkpoint on success and on failure."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        validator = FakeValidator()
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store, validator=validator)

        context = EpisodeContext(episode_id="ep1")
        context.approve("alice")
        ir = _valid_episode_ir()
        llm.responses.compile_script_to_ir = ir.model_dump()

        pipeline.compile_to_ir(context, "Approved script", style_pack_id="pack1")

        assert len(store.saved) == 1
        assert store.saved[0].state.name == "APPROVED"
        assert store.saved[0].episode_ir is not None


    def test_stage3_compile_to_ir_schema_validation_failure_marks_failed(self) -> None:
        """Stage 3: Pydantic schema validation failure marks context FAILED and raises
        ValidationError."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        validator = FakeValidator()
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store, validator=validator)

        context = EpisodeContext(episode_id="ep1")
        context.approve("alice")

        # LLM returns invalid IR (missing required fields)
        llm.responses.compile_script_to_ir = {"episode_id": "ep1"}

        with pytest.raises(ValidationError, match="EpisodeIR schema validation failed"):
            pipeline.compile_to_ir(context, "Approved script", style_pack_id="pack1")

        assert context.state.name == "FAILED"
        assert context.failure_reason is not None
        assert "Schema validation failed" in context.failure_reason
        assert len(store.saved) == 1

    def test_stage3_compile_to_ir_schema_validation_failure_preserves_checkpoint(self) -> None:
        """Stage 3: schema validation failure saves checkpoint with FAILED state."""
        llm = FakeLLMProvider()
        store = FakeCheckpointStore()
        pipeline = StoryPipeline(llm=llm, checkpoint_store=store)

        context = EpisodeContext(episode_id="ep1")
        context.approve("alice")
        llm.responses.compile_script_to_ir = {"episode_id": "ep1"}

        with pytest.raises(ValidationError):
            pipeline.compile_to_ir(context, "Approved script", style_pack_id="pack1")

        # Verify checkpoint was saved with FAILED state
        assert len(store.saved) == 1
        saved_ctx = store.saved[0]
        assert saved_ctx.state.name == "FAILED"
        assert saved_ctx.failure_reason is not None


class TestStoryPipelineIntegration:
    """Integration tests with real SQLiteCheckpointCaretaker."""

    def test_full_happy_path_with_checkpoints(self, tmp_path: Path) -> None:
        """Full pipeline: draft -> approve -> compile with real checkpoint store."""
        db_path = tmp_path / "test.db"
        with SQLiteCheckpointCaretaker(db_path) as store:
            llm = FakeLLMProvider()
            ir = _valid_episode_ir()
            llm.responses.compile_script_to_ir = ir.model_dump()
            pipeline = StoryPipeline(llm=llm, checkpoint_store=store)

            # Stage 1
            draft_result = pipeline.draft_script("ep1", "Raw story")
            assert draft_result.state_name == "DRAFT"

            # Verify checkpoint exists
            loaded = store.load("ep1")
            assert loaded is not None
            assert loaded.state.name == "DRAFT"

            # Stage 2
            context = loaded
            approved = pipeline.approve_script(
                context, approver="alice", edited_script="Edited script"
            )
            assert approved == "Edited script"

            # Verify checkpoint updated
            loaded = store.load("ep1")
            assert loaded is not None
            assert loaded.state.name == "APPROVED"
            assert loaded.approved_by == "alice"

            # Stage 3
            compile_result = pipeline.compile_to_ir(loaded, approved, style_pack_id="pack1")
            assert compile_result.state_name == "APPROVED"
            assert compile_result.episode_ir.episode_id == "ep1"

            # Verify final checkpoint
            loaded = store.load("ep1")
            assert loaded is not None
            assert loaded.state.name == "APPROVED"
            assert loaded.episode_ir is not None
            assert loaded.episode_ir.episode_id == "ep1"

    def test_crash_resume_after_approve(self, tmp_path: Path) -> None:
        """Crash-resume: save after approve, reopen DB, load context, run compile."""
        db_path = tmp_path / "test.db"
        ir = _valid_episode_ir()

        # First session: draft + approve
        with SQLiteCheckpointCaretaker(db_path) as store:
            llm = FakeLLMProvider()
            pipeline = StoryPipeline(llm=llm, checkpoint_store=store)

            pipeline.draft_script("ep1", "Raw story")
            context = store.load("ep1")
            assert context is not None
            pipeline.approve_script(context, approver="alice", edited_script="Human edited")
            # Context is saved by pipeline

        # Simulate crash/restart: reopen DB
        with SQLiteCheckpointCaretaker(db_path) as store:
            loaded = store.load("ep1")
            assert loaded is not None
            assert loaded.state.name == "APPROVED"
            assert loaded.approved_by == "alice"
            assert loaded.episode_id == "ep1"

            # Continue with Stage 3
            llm = FakeLLMProvider()
            llm.responses.compile_script_to_ir = ir.model_dump()
            pipeline = StoryPipeline(llm=llm, checkpoint_store=store)

            result = pipeline.compile_to_ir(loaded, "Human edited", style_pack_id="pack1")
            assert isinstance(result, CompiledEpisodeResult)
            assert result.episode_ir.episode_id == "ep1"

            # Final checkpoint
            final = store.load("ep1")
            assert final is not None
            assert final.episode_ir is not None
            assert final.episode_ir.episode_id == "ep1"