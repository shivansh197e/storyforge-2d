"""Story Pipeline - Application-layer orchestration for Stages 1-3 with HITL Gate."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from storyforge.application.state_machine import EpisodeContext
from storyforge.application.validators import ValidationResult, run_validation_chain
from storyforge.domain.errors import InvalidStateTransitionError, StudioPluginError
from storyforge.domain.ir import EpisodeIR
from storyforge.domain.protocols import ILLMProvider


@runtime_checkable
class ICheckpointStore(Protocol):
    """Protocol for checkpoint persistence (Dependency Inversion)."""

    def save(self, context: EpisodeContext) -> object:
        """Save checkpoint snapshot."""
        ...

    def load(self, episode_id: str) -> EpisodeContext | None:
        """Load and rehydrate EpisodeContext."""
        ...


@runtime_checkable
class ICheckpointListingStore(Protocol):
    """Optional protocol for checkpoint stores that support summary listing."""

    def list_summaries(self) -> list[dict[str, object]]:
        """List compact checkpoint summaries."""
        ...


@runtime_checkable
class IValidator(Protocol):
    """Protocol for validation chain."""

    def __call__(self, episode: EpisodeIR) -> ValidationResult:
        """Run validation on episode."""
        ...


@dataclass(frozen=True, slots=True)
class DraftScriptResult:
    """Result of Stage 1: draft script generation."""
    episode_id: str
    raw_story: str
    formatted_script: str
    state_name: str


@dataclass(frozen=True, slots=True)
class CompiledEpisodeResult:
    """Result of Stage 3: compiled EpisodeIR with validation."""
    episode_id: str
    episode_ir: EpisodeIR
    validation: ValidationResult
    state_name: str


class ValidationError(StudioPluginError):
    """Validation error for pipeline stages."""

    def __init__(self, message: str, details: dict[str, object] | None = None) -> None:
        super().__init__(
            message=message,
            provider="story_pipeline",
            retryable=False,
            details=details,
        )


class StoryPipeline:
    """Orchestrates Stages 1-3 with Human-in-the-Loop (HITL) gate."""

    def __init__(
        self,
        llm: ILLMProvider,
        checkpoint_store: ICheckpointStore | None = None,
        validator: IValidator | None = None,
    ) -> None:
        self._llm = llm
        self._checkpoint_store = checkpoint_store
        self._validator = validator

    def _save_checkpoint(self, context: EpisodeContext) -> None:
        if self._checkpoint_store is not None:
            self._checkpoint_store.save(context)

    def draft_script(
        self,
        episode_id: str,
        raw_story: str,
        *,
        target_minutes: int = 15,
    ) -> DraftScriptResult:
        """Stage 1: Generate formatted script from raw story."""
        if not episode_id or not episode_id.strip():
            raise ValidationError("episode_id cannot be blank")
        if not raw_story or not raw_story.strip():
            raise ValidationError("raw_story cannot be blank")

        formatted_script = self._llm.format_story_to_script(
            raw_story, target_minutes=target_minutes
        )

        context = EpisodeContext(episode_id=episode_id.strip())
        self._save_checkpoint(context)

        return DraftScriptResult(
            episode_id=episode_id.strip(),
            raw_story=raw_story,
            formatted_script=formatted_script,
            state_name="DRAFT",
        )

    def approve_script(
        self,
        context: EpisodeContext,
        *,
        approver: str,
        edited_script: str,
    ) -> str:
        """Stage 2: Human-in-the-Loop approval gate (DRAFT -> APPROVED)."""
        if not edited_script or not edited_script.strip():
            raise ValidationError("edited_script cannot be blank")

        context.approve(approver)
        self._save_checkpoint(context)

        return edited_script.strip()

    def compile_to_ir(
        self,
        context: EpisodeContext,
        approved_script: str,
        *,
        style_pack_id: str,
    ) -> CompiledEpisodeResult:
        """Stage 3: Compile approved script to EpisodeIR with validation."""
        if context.state.name != "APPROVED":
            raise InvalidStateTransitionError(
                message="Cannot compile unapproved script; must be in APPROVED state",
                provider="story_pipeline",
                details={
                    "current_state": context.state.name,
                    "required_state": "APPROVED",
                },
            )

        raw_ir = self._llm.compile_script_to_ir(approved_script, style_pack_id=style_pack_id)
        try:
            episode_ir = EpisodeIR.model_validate(raw_ir)
        except Exception as err:
            context.fail(f"Schema validation failed: {err}")
            self._save_checkpoint(context)
            raise ValidationError(
                "EpisodeIR schema validation failed", details={"error": str(err)}
            ) from err

        if self._validator is not None:
            validation = self._validator(episode_ir)
        else:
            validation = run_validation_chain(episode_ir)

        if not validation.is_valid:
            error_details: dict[str, object] = {
                "issues": [
                    {
                        "code": i.code,
                        "message": i.message,
                        "severity": i.severity,
                        "location": i.location,
                    }
                    for i in validation.issues
                ]
            }
            error_msg = "; ".join(
                i.message for i in validation.issues if i.severity == "error"
            )
            context.fail("Validation failed: " + error_msg)
            self._save_checkpoint(context)
            raise ValidationError(
                f"EpisodeIR validation failed: {error_msg}"
                if error_msg
                else "EpisodeIR validation failed",
                details=error_details,
            )

        context.episode_ir = episode_ir
        self._save_checkpoint(context)

        return CompiledEpisodeResult(
            episode_id=context.episode_id,
            episode_ir=episode_ir,
            validation=validation,
            state_name=context.state.name,
        )