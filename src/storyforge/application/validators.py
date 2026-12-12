"""IR Validators - Chain of Responsibility pattern for EpisodeIR validation."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal

from storyforge.domain.ir import (
    ActIR,
    EpisodeIR,
    SceneIR,
    ShotIR,
)
from storyforge.domain.timeline import build_timeline_from_ir


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Single validation issue found during IR validation."""
    code: str
    message: str
    severity: Literal["error", "warning"]
    location: str


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Result of running a validation chain."""
    is_valid: bool
    issues: tuple[ValidationIssue, ...]

    @classmethod
    def from_issues(cls, issues: list[ValidationIssue]) -> ValidationResult:
        """Create ValidationResult from list of issues."""
        has_errors = any(issue.severity == "error" for issue in issues)
        sorted_issues = sorted(
            issues,
            key=lambda i: (i.severity == "warning", i.code, i.location),
        )
        return cls(is_valid=not has_errors, issues=tuple(sorted_issues))


class IRValidator(ABC):
    """Abstract base validator in the chain."""

    def __init__(self) -> None:
        self._next: IRValidator | None = None

    def set_next(self, nxt: IRValidator) -> IRValidator:
        """Set the next validator in the chain and return it for chaining."""
        self._next = nxt
        return nxt

    def validate(
        self,
        episode: EpisodeIR,
        available_assets: frozenset[str] | None = None,
    ) -> list[ValidationIssue]:
        """Run this validator and forward to next in chain."""
        issues = self._check(episode, available_assets)
        if self._next:
            issues.extend(self._next.validate(episode, available_assets))
        return issues

    @abstractmethod
    def _check(
        self,
        episode: EpisodeIR,
        available_assets: frozenset[str] | None,
    ) -> list[ValidationIssue]:
        """Perform the actual validation check."""
        ...


class SchemaValidator(IRValidator):
    """Validates basic EpisodeIR schema constraints."""

    def _check(
        self,
        episode: EpisodeIR,
        available_assets: frozenset[str] | None,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        if episode.width != 1920:
            issues.append(ValidationIssue(
                code="INVALID_SCHEMA",
                message=f"width must be 1920, got {episode.width}",
                severity="error",
                location="episode.width",
            ))

        if episode.height != 1080:
            issues.append(ValidationIssue(
                code="INVALID_SCHEMA",
                message=f"height must be 1080, got {episode.height}",
                severity="error",
                location="episode.height",
            ))

        if not episode.episode_id or not episode.episode_id.strip():
            issues.append(ValidationIssue(
                code="INVALID_SCHEMA",
                message="episode_id cannot be empty",
                severity="error",
                location="episode.episode_id",
            ))

        if not episode.title or not episode.title.strip():
            issues.append(ValidationIssue(
                code="INVALID_SCHEMA",
                message="title cannot be empty",
                severity="error",
                location="episode.title",
            ))

        if not episode.style_pack_id or not episode.style_pack_id.strip():
            issues.append(ValidationIssue(
                code="INVALID_SCHEMA",
                message="style_pack_id cannot be empty",
                severity="error",
                location="episode.style_pack_id",
            ))

        return issues


class AssetExistsValidator(IRValidator):
    """Validates that all required assets exist in available_assets."""

    def _check(
        self,
        episode: EpisodeIR,
        available_assets: frozenset[str] | None,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        if available_assets is None:
            return issues

        timeline = build_timeline_from_ir(episode)
        required_assets = timeline.collect_asset_ids()
        missing = sorted(required_assets - available_assets)

        for asset_id in missing:
            issues.append(ValidationIssue(
                code="MISSING_ASSET",
                message=f"Required asset '{asset_id}' not found in available assets",
                severity="error",
                location=f"asset:{asset_id}",
            ))

        return issues


class DurationBudgetValidator(IRValidator):
    """Validates episode duration is within budget."""

    def __init__(
        self,
        min_duration_sec: float = 5.0,
        max_duration_sec: float = 1200.0,
    ) -> None:
        super().__init__()
        if not (0.0 <= min_duration_sec <= max_duration_sec):
            raise ValueError("min_duration_sec must be >= 0.0 and <= max_duration_sec")
        self.min_duration_sec = min_duration_sec
        self.max_duration_sec = max_duration_sec

    def _check(
        self,
        episode: EpisodeIR,
        available_assets: frozenset[str] | None,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        timeline = build_timeline_from_ir(episode)
        duration = timeline.duration_sec()

        if not (self.min_duration_sec <= duration <= self.max_duration_sec):
            msg = (
                f"Episode duration {duration:.1f}s outside allowed range "
                f"[{self.min_duration_sec}, {self.max_duration_sec}]"
            )
            issues.append(ValidationIssue(
                code="DURATION_OUT_OF_RANGE",
                message=msg,
                severity="error",
                location="episode.duration_sec",
            ))

        return issues


class SafeMarginsValidator(IRValidator):
    """Validates camera pans, overlay text, and dialogue lengths are within safe margins."""

    def _check(
        self,
        episode: EpisodeIR,
        available_assets: frozenset[str] | None,
    ) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []

        for act in episode.acts:
            for scene in act.scenes:
                for shot in scene.shots:
                    self._check_camera_pan(shot, act, scene, issues)
                    self._check_overlay_text(shot, act, scene, issues)
                    self._check_dialogue_text(shot, act, scene, issues)

        return issues

    def _check_camera_pan(
        self,
        shot: ShotIR,
        act: ActIR,
        scene: SceneIR,
        issues: list[ValidationIssue],
    ) -> None:
        base_loc = f"act.{act.act_number}.scene.{scene.scene_id}.shot.{shot.shot_id}.camera"
        if not (-0.5 <= shot.camera.pan_x <= 0.5):
            issues.append(ValidationIssue(
                code="CAMERA_PAN_OUT_OF_BOUNDS",
                message=(
                    f"Shot {shot.shot_id} camera pan_x {shot.camera.pan_x} "
                    f"outside [-0.5, 0.5]"
                ),
                severity="error",
                location=f"{base_loc}.pan_x",
            ))
        if not (-0.5 <= shot.camera.pan_y <= 0.5):
            issues.append(ValidationIssue(
                code="CAMERA_PAN_OUT_OF_BOUNDS",
                message=(
                    f"Shot {shot.shot_id} camera pan_y {shot.camera.pan_y} "
                    f"outside [-0.5, 0.5]"
                ),
                severity="error",
                location=f"{base_loc}.pan_y",
            ))

    def _check_overlay_text(
        self,
        shot: ShotIR,
        act: ActIR,
        scene: SceneIR,
        issues: list[ValidationIssue],
    ) -> None:
        base_loc = f"act.{act.act_number}.scene.{scene.scene_id}.shot.{shot.shot_id}.overlay.text"
        for overlay in shot.overlays:
            if not overlay.text:
                continue
            text_len = len(overlay.text)
            if text_len > 200:
                issues.append(ValidationIssue(
                    code="OVERLAY_TEXT_TOO_LONG",
                    message=f"Overlay text length {text_len} exceeds 200 characters",
                    severity="error",
                    location=base_loc,
                ))
            elif text_len > 120:
                issues.append(ValidationIssue(
                    code="OVERLAY_TEXT_LONG",
                    message=f"Overlay text length {text_len} exceeds 120 characters",
                    severity="warning",
                    location=base_loc,
                ))

    def _check_dialogue_text(
        self,
        shot: ShotIR,
        act: ActIR,
        scene: SceneIR,
        issues: list[ValidationIssue],
    ) -> None:
        for line in shot.dialogue:
            text_len = len(line.text)
            if text_len > 500:
                issues.append(ValidationIssue(
                    code="DIALOGUE_TOO_LONG",
                    message=f"Dialogue line length {text_len} exceeds 500 characters",
                    severity="error",
                    location=(
                        f"act.{act.act_number}.scene.{scene.scene_id}."
                        f"shot.{shot.shot_id}.dialogue.{line.speaker_id}"
                    ),
                ))


def build_default_validation_chain(
    min_duration_sec: float = 5.0,
    max_duration_sec: float = 1200.0,
) -> IRValidator:
    """Build the default validation chain."""
    schema = SchemaValidator()
    assets = AssetExistsValidator()
    duration = DurationBudgetValidator(min_duration_sec, max_duration_sec)
    margins = SafeMarginsValidator()

    schema.set_next(assets).set_next(duration).set_next(margins)
    return schema


def run_validation_chain(
    episode: EpisodeIR,
    available_assets: frozenset[str] | None = None,
    chain: IRValidator | None = None,
) -> ValidationResult:
    """Run the validation chain and return a ValidationResult."""
    if chain is None:
        chain = build_default_validation_chain()
    issues = chain.validate(episode, available_assets)
    return ValidationResult.from_issues(issues)