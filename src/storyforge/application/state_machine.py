"""HITL Episode State Machine - 6-state lifecycle with State Pattern."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

from storyforge.domain.errors import InvalidStateTransitionError
from storyforge.domain.ir import EpisodeIR


class EpisodeState(ABC):
    """Abstract base state for episode lifecycle."""

    @property
    @abstractmethod
    def name(self) -> str:
        """State name identifier."""
        ...

    @abstractmethod
    def approve(self, context: EpisodeContext, approver: str) -> None:
        """Transition to APPROVED state."""
        ...

    @abstractmethod
    def reject_to_draft(self, context: EpisodeContext) -> None:
        """Transition back to DRAFT state."""
        ...

    @abstractmethod
    def mark_voiced(self, context: EpisodeContext) -> None:
        """Transition to VOICED state."""
        ...

    @abstractmethod
    def mark_rendered(self, context: EpisodeContext) -> None:
        """Transition to RENDERED state."""
        ...

    @abstractmethod
    def mark_mastered(self, context: EpisodeContext) -> None:
        """Transition to MASTERED state."""
        ...

    @abstractmethod
    def fail(self, context: EpisodeContext, reason: str) -> None:
        """Transition to FAILED state."""
        ...

    @abstractmethod
    def retry_to_draft(self, context: EpisodeContext) -> None:
        """Transition from FAILED back to DRAFT state."""
        ...

    def _transition(self, context: EpisodeContext, new_state: EpisodeState) -> None:
        """Perform state transition and record history."""
        context._transition_to(new_state)

    def _raise_invalid(self, context: EpisodeContext, action: str) -> None:
        """Raise InvalidStateTransitionError with current state and action."""
        raise InvalidStateTransitionError(
            message=f"Cannot {action} from {self.name} state",
            provider="state_machine",
            details={"from_state": self.name, "action": action},
        )


class DraftState(EpisodeState):
    """DRAFT - Initial state, episode can be edited freely."""

    @property
    def name(self) -> str:
        return "DRAFT"

    def approve(self, context: EpisodeContext, approver: str) -> None:
        if not approver or not approver.strip():
            raise InvalidStateTransitionError(
                message="Approver name cannot be empty",
                provider="state_machine",
                details={"from_state": self.name, "action": "approve"},
            )
        context.approved_by = approver.strip()
        self._transition(context, ApprovedState())

    def reject_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "reject_to_draft")

    def mark_voiced(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_voiced")

    def mark_rendered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_rendered")

    def mark_mastered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_mastered")

    def fail(self, context: EpisodeContext, reason: str) -> None:
        if not reason or not reason.strip():
            raise InvalidStateTransitionError(
                message="Failure reason cannot be empty",
                provider="state_machine",
                details={"from_state": self.name, "action": "fail"},
            )
        context.failure_reason = reason.strip()
        self._transition(context, FailedState())

    def retry_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "retry_to_draft")


class ApprovedState(EpisodeState):
    """APPROVED - Episode approved by human, ready for voice synthesis."""

    @property
    def name(self) -> str:
        return "APPROVED"

    def approve(self, context: EpisodeContext, approver: str) -> None:
        self._raise_invalid(context, "approve")

    def reject_to_draft(self, context: EpisodeContext) -> None:
        context.approved_by = None
        self._transition(context, DraftState())

    def mark_voiced(self, context: EpisodeContext) -> None:
        self._transition(context, VoicedState())

    def mark_rendered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_rendered")

    def mark_mastered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_mastered")

    def fail(self, context: EpisodeContext, reason: str) -> None:
        if not reason or not reason.strip():
            raise InvalidStateTransitionError(
                message="Failure reason cannot be empty",
                provider="state_machine",
                details={"from_state": self.name, "action": "fail"},
            )
        context.failure_reason = reason.strip()
        self._transition(context, FailedState())

    def retry_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "retry_to_draft")


class VoicedState(EpisodeState):
    """VOICED - Dialogue synthesized, ready for rendering."""

    @property
    def name(self) -> str:
        return "VOICED"

    def approve(self, context: EpisodeContext, approver: str) -> None:
        self._raise_invalid(context, "approve")

    def reject_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "reject_to_draft")

    def mark_voiced(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_voiced")

    def mark_rendered(self, context: EpisodeContext) -> None:
        self._transition(context, RenderedState())

    def mark_mastered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_mastered")

    def fail(self, context: EpisodeContext, reason: str) -> None:
        if not reason or not reason.strip():
            raise InvalidStateTransitionError(
                message="Failure reason cannot be empty",
                provider="state_machine",
                details={"from_state": self.name, "action": "fail"},
            )
        context.failure_reason = reason.strip()
        self._transition(context, FailedState())

    def retry_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "retry_to_draft")


class RenderedState(EpisodeState):
    """RENDERED - Video chunks rendered, ready for mastering."""

    @property
    def name(self) -> str:
        return "RENDERED"

    def approve(self, context: EpisodeContext, approver: str) -> None:
        self._raise_invalid(context, "approve")

    def reject_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "reject_to_draft")

    def mark_voiced(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_voiced")

    def mark_rendered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_rendered")

    def mark_mastered(self, context: EpisodeContext) -> None:
        self._transition(context, MasteredState())

    def fail(self, context: EpisodeContext, reason: str) -> None:
        if not reason or not reason.strip():
            raise InvalidStateTransitionError(
                message="Failure reason cannot be empty",
                provider="state_machine",
                details={"from_state": self.name, "action": "fail"},
            )
        context.failure_reason = reason.strip()
        self._transition(context, FailedState())

    def retry_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "retry_to_draft")


class MasteredState(EpisodeState):
    """MASTERED - Terminal state, episode fully produced."""

    @property
    def name(self) -> str:
        return "MASTERED"

    def approve(self, context: EpisodeContext, approver: str) -> None:
        self._raise_invalid(context, "approve")

    def reject_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "reject_to_draft")

    def mark_voiced(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_voiced")

    def mark_rendered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_rendered")

    def mark_mastered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_mastered")

    def fail(self, context: EpisodeContext, reason: str) -> None:
        self._raise_invalid(context, "fail")

    def retry_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "retry_to_draft")


class FailedState(EpisodeState):
    """FAILED - Episode production failed, can retry to draft."""

    @property
    def name(self) -> str:
        return "FAILED"

    def approve(self, context: EpisodeContext, approver: str) -> None:
        self._raise_invalid(context, "approve")

    def reject_to_draft(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "reject_to_draft")

    def mark_voiced(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_voiced")

    def mark_rendered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_rendered")

    def mark_mastered(self, context: EpisodeContext) -> None:
        self._raise_invalid(context, "mark_mastered")

    def fail(self, context: EpisodeContext, reason: str) -> None:
        self._raise_invalid(context, "fail")

    def retry_to_draft(self, context: EpisodeContext) -> None:
        context.failure_reason = None
        context.approved_by = None
        self._transition(context, DraftState())


@dataclass(frozen=False, slots=True)
class EpisodeContext:
    """Context holding episode state and metadata."""

    episode_id: str
    episode_ir: EpisodeIR | None = None
    _state: EpisodeState = field(default_factory=DraftState)
    _history: list[str] = field(default_factory=lambda: ["DRAFT"])
    approved_by: str | None = None
    failure_reason: str | None = None

    @property
    def state(self) -> EpisodeState:
        """Current state (read-only)."""
        return self._state

    @property
    def history(self) -> tuple[str, ...]:
        """Immutable history of state names."""
        return tuple(self._history)

    def _transition_to(self, new_state: EpisodeState) -> None:
        """Internal transition helper."""
        self._state = new_state
        self._history.append(new_state.name)

    @classmethod
    def rehydrate(
        cls,
        episode_id: str,
        state_name: str,
        episode_ir: EpisodeIR | None,
        history: tuple[str, ...],
        approved_by: str | None = None,
        failure_reason: str | None = None,
    ) -> EpisodeContext:
        """Rehydrate EpisodeContext from persisted state (Memento pattern)."""
        state_map = {
            "DRAFT": DraftState(),
            "APPROVED": ApprovedState(),
            "VOICED": VoicedState(),
            "RENDERED": RenderedState(),
            "MASTERED": MasteredState(),
            "FAILED": FailedState(),
        }
        state = state_map.get(state_name)
        if state is None:
            raise ValueError(f"Unknown state name: {state_name}")
        ctx = cls(
            episode_id=episode_id,
            episode_ir=episode_ir,
            _state=state,
            _history=list(history),
            approved_by=approved_by,
            failure_reason=failure_reason,
        )
        return ctx

    def approve(self, approver: str) -> None:
        """Approve episode for voice synthesis."""
        self.state.approve(self, approver)

    def reject_to_draft(self) -> None:
        """Reject approved episode back to draft."""
        self.state.reject_to_draft(self)

    def mark_voiced(self) -> None:
        """Mark episode as voiced (TTS complete)."""
        self.state.mark_voiced(self)

    def mark_rendered(self) -> None:
        """Mark episode as rendered (video chunks complete)."""
        self.state.mark_rendered(self)

    def mark_mastered(self) -> None:
        """Mark episode as mastered (final output complete)."""
        self.state.mark_mastered(self)

    def fail(self, reason: str) -> None:
        """Mark episode as failed with reason."""
        if not reason or not reason.strip():
            raise InvalidStateTransitionError(
                message="Failure reason cannot be empty",
                provider="state_machine",
                details={"from_state": self.state.name, "action": "fail"},
            )
        self.state.fail(self, reason)

    def retry_to_draft(self) -> None:
        """Retry failed episode from draft."""
        self.state.retry_to_draft(self)