"""Tests for HITL Episode State Machine."""
from __future__ import annotations

import pytest

from storyforge.application.state_machine import EpisodeContext
from storyforge.domain.errors import InvalidStateTransitionError
from storyforge.domain.ir import (
    ActIR,
    DialogueLineIR,
    EpisodeIR,
    SceneIR,
    ShotIR,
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


class TestStateMachineTransitions:
    """Test the full state transition matrix."""

    def test_happy_path_draft_to_mastered(self) -> None:
        """Test DRAFT -> APPROVED -> VOICED -> RENDERED -> MASTERED."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())

        # Initial state
        assert ctx.state.name == "DRAFT"
        assert ctx.history == ("DRAFT",)

        # DRAFT -> APPROVED
        ctx.approve("alice")
        assert ctx.state.name == "APPROVED"
        assert ctx.approved_by == "alice"
        assert ctx.history == ("DRAFT", "APPROVED")

        # APPROVED -> VOICED
        ctx.mark_voiced()
        assert ctx.state.name == "VOICED"
        assert ctx.history == ("DRAFT", "APPROVED", "VOICED")

        # VOICED -> RENDERED
        ctx.mark_rendered()
        assert ctx.state.name == "RENDERED"
        assert ctx.history == ("DRAFT", "APPROVED", "VOICED", "RENDERED")

        # RENDERED -> MASTERED
        ctx.mark_mastered()
        assert ctx.state.name == "MASTERED"
        assert ctx.history == ("DRAFT", "APPROVED", "VOICED", "RENDERED", "MASTERED")

    def test_reject_to_draft(self) -> None:
        """Test APPROVED -> DRAFT clears approved_by."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.reject_to_draft()

        assert ctx.state.name == "DRAFT"
        assert ctx.approved_by is None
        assert ctx.history == ("DRAFT", "APPROVED", "DRAFT")

    def test_fail_from_draft(self) -> None:
        """Test DRAFT -> FAILED."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.fail("budget exceeded")

        assert ctx.state.name == "FAILED"
        assert ctx.failure_reason == "budget exceeded"
        assert ctx.history == ("DRAFT", "FAILED")

    def test_fail_from_approved(self) -> None:
        """Test APPROVED -> FAILED."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.fail("voice synthesis failed")

        assert ctx.state.name == "FAILED"
        assert ctx.failure_reason == "voice synthesis failed"

    def test_fail_from_voiced(self) -> None:
        """Test VOICED -> FAILED."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.mark_voiced()
        ctx.fail("render failed")

        assert ctx.state.name == "FAILED"
        assert ctx.failure_reason == "render failed"

    def test_fail_from_rendered(self) -> None:
        """Test RENDERED -> FAILED."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.mark_voiced()
        ctx.mark_rendered()
        ctx.fail("mastering failed")

        assert ctx.state.name == "FAILED"
        assert ctx.failure_reason == "mastering failed"

    def test_retry_to_draft(self) -> None:
        """Test FAILED -> DRAFT clears failure_reason and approved_by."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.fail("some error")
        ctx.retry_to_draft()

        assert ctx.state.name == "DRAFT"
        assert ctx.failure_reason is None
        assert ctx.approved_by is None
        assert ctx.history == ("DRAFT", "APPROVED", "FAILED", "DRAFT")


class TestStateMachineInvalidTransitions:
    """Test that invalid transitions raise InvalidStateTransitionError."""

    def test_empty_approver_rejected(self) -> None:
        """Empty approver name must be rejected."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        with pytest.raises(InvalidStateTransitionError) as exc:
            ctx.approve("")
        assert exc.value.provider == "state_machine"
        assert exc.value.details["action"] == "approve"

    def test_whitespace_approver_rejected(self) -> None:
        """Whitespace-only approver name must be rejected."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        with pytest.raises(InvalidStateTransitionError):
            ctx.approve("   ")

    def test_draft_to_voiced_bypass(self) -> None:
        """DRAFT -> VOICED must be rejected (skips human approval)."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        with pytest.raises(InvalidStateTransitionError) as exc:
            ctx.mark_voiced()
        assert exc.value.details["from_state"] == "DRAFT"
        assert exc.value.details["action"] == "mark_voiced"

    def test_draft_to_rendered_bypass(self) -> None:
        """DRAFT -> RENDERED must be rejected."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_rendered()

    def test_draft_to_mastered_bypass(self) -> None:
        """DRAFT -> MASTERED must be rejected."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_mastered()

    def test_approved_to_rendered_bypass(self) -> None:
        """APPROVED -> RENDERED must be rejected (skips VOICED)."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_rendered()

    def test_approved_to_mastered_bypass(self) -> None:
        """APPROVED -> MASTERED must be rejected."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_mastered()

    def test_voiced_to_mastered_bypass(self) -> None:
        """VOICED -> MASTERED must be rejected (skips RENDERED)."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.mark_voiced()
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_mastered()

    def test_no_action_on_mastered(self) -> None:
        """No action allowed from terminal MASTERED state."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.mark_voiced()
        ctx.mark_rendered()
        ctx.mark_mastered()

        with pytest.raises(InvalidStateTransitionError):
            ctx.approve("bob")
        with pytest.raises(InvalidStateTransitionError):
            ctx.reject_to_draft()
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_voiced()
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_rendered()
        with pytest.raises(InvalidStateTransitionError):
            ctx.mark_mastered()
        with pytest.raises(InvalidStateTransitionError):
            ctx.fail("error")
        with pytest.raises(InvalidStateTransitionError):
            ctx.retry_to_draft()

    def test_reject_to_draft_only_from_approved(self) -> None:
        """reject_to_draft only valid from APPROVED."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        with pytest.raises(InvalidStateTransitionError):
            ctx.reject_to_draft()

        ctx.approve("alice")
        ctx.mark_voiced()
        with pytest.raises(InvalidStateTransitionError):
            ctx.reject_to_draft()

    def test_retry_to_draft_only_from_failed(self) -> None:
        """retry_to_draft only valid from FAILED."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        with pytest.raises(InvalidStateTransitionError):
            ctx.retry_to_draft()

        ctx.approve("alice")
        with pytest.raises(InvalidStateTransitionError):
            ctx.retry_to_draft()


class TestStateMachineHistory:
    """Test that history is recorded correctly."""

    def test_history_records_all_transitions(self) -> None:
        """History should record every state name."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        ctx.approve("alice")
        ctx.reject_to_draft()
        ctx.approve("bob")
        ctx.mark_voiced()
        ctx.mark_rendered()
        ctx.mark_mastered()

        assert ctx.history == (
            "DRAFT",
            "APPROVED",
            "DRAFT",
            "APPROVED",
            "VOICED",
            "RENDERED",
            "MASTERED",
        )

    def test_initial_history_is_draft(self) -> None:
        """Initial history should contain only DRAFT."""
        ctx = EpisodeContext(episode_id="ep1", episode_ir=_minimal_episode_ir())
        assert ctx.history == ("DRAFT",)