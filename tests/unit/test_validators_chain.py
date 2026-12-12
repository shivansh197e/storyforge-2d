"""Tests for IR Validators Chain of Responsibility."""
from __future__ import annotations

from storyforge.application.validators import (
    AssetExistsValidator,
    DurationBudgetValidator,
    SafeMarginsValidator,
    SchemaValidator,
    ValidationIssue,
    ValidationResult,
    build_default_validation_chain,
    run_validation_chain,
)
from storyforge.domain.ir import (
    ActIR,
    CameraMotionIR,
    DialogueLineIR,
    EpisodeIR,
    OverlayIR,
    SceneIR,
    ShotIR,
)


def _valid_episode_ir() -> EpisodeIR:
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
                                camera=CameraMotionIR(pan_x=0.0, pan_y=0.0),
                                dialogue=(
                                    DialogueLineIR(
                                        speaker_id="sp1",
                                        text="Hello world",
                                        pose_id="pose1",
                                    ),
                                ),
                                overlays=(),
                            ),
                        ),
                    ),
                ),
            ),
        ),
    )


def _valid_assets() -> frozenset[str]:
    """Set of valid asset IDs."""
    return frozenset({"bg1", "pose1"})


class TestSchemaValidator:
    """Tests for SchemaValidator."""

    def test_valid_episode_passes(self) -> None:
        validator = SchemaValidator()
        issues = validator.validate(_valid_episode_ir())
        assert issues == []

    def test_invalid_width_fails(self) -> None:
        ep = _valid_episode_ir()
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
            width=1280,
            height=ep.height,
            acts=ep.acts,
        )
        validator = SchemaValidator()
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "INVALID_SCHEMA"
        assert issues[0].severity == "error"
        assert "width" in issues[0].location

    def test_invalid_height_fails(self) -> None:
        ep = _valid_episode_ir()
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
            width=ep.width,
            height=720,
            acts=ep.acts,
        )
        validator = SchemaValidator()
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "INVALID_SCHEMA"

    def test_empty_episode_id_fails(self) -> None:
        ep = _valid_episode_ir()
        ep = EpisodeIR(
            episode_id="",
            title=ep.title,
            style_pack_id=ep.style_pack_id,
            acts=ep.acts,
        )
        validator = SchemaValidator()
        issues = validator.validate(ep)
        assert any(i.code == "INVALID_SCHEMA" and "episode_id" in i.location for i in issues)

    def test_empty_title_fails(self) -> None:
        ep = _valid_episode_ir()
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title="",
            style_pack_id=ep.style_pack_id,
            acts=ep.acts,
        )
        validator = SchemaValidator()
        issues = validator.validate(ep)
        assert any(i.code == "INVALID_SCHEMA" and "title" in i.location for i in issues)

    def test_empty_style_pack_id_fails(self) -> None:
        ep = _valid_episode_ir()
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id="",
            acts=ep.acts,
        )
        validator = SchemaValidator()
        issues = validator.validate(ep)
        assert any(i.code == "INVALID_SCHEMA" and "style_pack_id" in i.location for i in issues)


class TestAssetExistsValidator:
    """Tests for AssetExistsValidator."""

    def test_all_assets_present_passes(self) -> None:
        validator = AssetExistsValidator()
        issues = validator.validate(_valid_episode_ir(), available_assets=_valid_assets())
        assert issues == []

    def test_missing_asset_fails(self) -> None:
        validator = AssetExistsValidator()
        issues = validator.validate(_valid_episode_ir(), available_assets=frozenset({"bg1"}))
        assert len(issues) == 1
        assert issues[0].code == "MISSING_ASSET"
        assert issues[0].severity == "error"
        assert "pose1" in issues[0].message

    def test_multiple_missing_assets_sorted(self) -> None:
        validator = AssetExistsValidator()
        issues = validator.validate(_valid_episode_ir(), available_assets=frozenset())
        assert len(issues) == 2
        assert issues[0].location == "asset:bg1"
        assert issues[1].location == "asset:pose1"

    def test_no_available_assets_skips_check(self) -> None:
        validator = AssetExistsValidator()
        issues = validator.validate(_valid_episode_ir(), available_assets=None)
        assert issues == []


class TestDurationBudgetValidator:
    """Tests for DurationBudgetValidator."""

    def test_duration_within_range_passes(self) -> None:
        validator = DurationBudgetValidator(min_duration_sec=5.0, max_duration_sec=1200.0)
        issues = validator.validate(_valid_episode_ir())
        assert issues == []

    def test_duration_below_min_fails(self) -> None:
        ep = _valid_episode_ir()
        # Create episode with very short duration
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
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
                                    duration_sec=1.0,
                                    background_id="bg1",
                                    camera=CameraMotionIR(pan_x=0.0, pan_y=0.0),
                                    dialogue=(),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        validator = DurationBudgetValidator(min_duration_sec=5.0, max_duration_sec=1200.0)
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "DURATION_OUT_OF_RANGE"
        assert issues[0].severity == "error"

    def test_duration_above_max_fails(self) -> None:
        ep = _valid_episode_ir()
        # Create episode with very long duration (multiple shots summing > 1200s)
        # Max shot duration is 45s, so need 27 shots (27 * 45 = 1215 > 1200)
        long_shots = tuple(
            ShotIR(
                shot_id=f"s{i}",
                duration_sec=45.0,
                background_id="bg1",
                camera=CameraMotionIR(pan_x=0.0, pan_y=0.0),
                dialogue=(),
            )
            for i in range(27)
        )
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
            acts=(
                ActIR(
                    act_number=1,
                    title="Act 1",
                    scenes=(
                        SceneIR(
                            scene_id="sc1",
                            shots=long_shots,
                        ),
                    ),
                ),
            ),
        )
        validator = DurationBudgetValidator(min_duration_sec=5.0, max_duration_sec=1200.0)
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "DURATION_OUT_OF_RANGE"


class TestSafeMarginsValidator:
    """Tests for SafeMarginsValidator."""

    def test_valid_camera_pans_pass(self) -> None:
        ep = _valid_episode_ir()
        validator = SafeMarginsValidator()
        issues = validator.validate(ep)
        assert issues == []

    def test_camera_pan_x_out_of_bounds_fails(self) -> None:
        ep = _valid_episode_ir()
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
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
                                    camera=CameraMotionIR(pan_x=0.6, pan_y=0.0),
                                    dialogue=(),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        validator = SafeMarginsValidator()
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "CAMERA_PAN_OUT_OF_BOUNDS"
        assert issues[0].severity == "error"
        assert "pan_x" in issues[0].location

    def test_camera_pan_y_out_of_bounds_fails(self) -> None:
        ep = _valid_episode_ir()
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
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
                                    camera=CameraMotionIR(pan_x=0.0, pan_y=-0.6),
                                    dialogue=(),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        validator = SafeMarginsValidator()
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "CAMERA_PAN_OUT_OF_BOUNDS"

    def test_overlay_text_too_long_error(self) -> None:
        ep = _valid_episode_ir()
        long_text = "x" * 201
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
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
                                    camera=CameraMotionIR(pan_x=0.0, pan_y=0.0),
                                    dialogue=(),
                                    overlays=(
                                        OverlayIR(overlay_type="thought_cloud", text=long_text),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        validator = SafeMarginsValidator()
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "OVERLAY_TEXT_TOO_LONG"
        assert issues[0].severity == "error"

    def test_overlay_text_long_warning(self) -> None:
        ep = _valid_episode_ir()
        medium_text = "x" * 150
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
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
                                    camera=CameraMotionIR(pan_x=0.0, pan_y=0.0),
                                    dialogue=(),
                                    overlays=(
                                        OverlayIR(overlay_type="thought_cloud", text=medium_text),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        validator = SafeMarginsValidator()
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "OVERLAY_TEXT_LONG"
        assert issues[0].severity == "warning"

    def test_dialogue_too_long_error(self) -> None:
        ep = _valid_episode_ir()
        long_text = "x" * 501
        ep = EpisodeIR(
            episode_id=ep.episode_id,
            title=ep.title,
            style_pack_id=ep.style_pack_id,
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
                                    camera=CameraMotionIR(pan_x=0.0, pan_y=0.0),
                                    dialogue=(
                                        DialogueLineIR(
                                            speaker_id="sp1",
                                            text=long_text,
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
        validator = SafeMarginsValidator()
        issues = validator.validate(ep)
        assert len(issues) == 1
        assert issues[0].code == "DIALOGUE_TOO_LONG"
        assert issues[0].severity == "error"


class TestValidationResult:
    """Tests for ValidationResult."""

    def test_is_valid_true_when_no_errors(self) -> None:
        issues = [
            ValidationIssue("WARN1", "warning", "warning", "loc1"),
            ValidationIssue("WARN2", "warning", "warning", "loc2"),
        ]
        result = ValidationResult.from_issues(issues)
        assert result.is_valid is True

    def test_is_valid_false_when_errors_present(self) -> None:
        issues = [
            ValidationIssue("WARN1", "warning", "warning", "loc1"),
            ValidationIssue("ERR1", "error", "error", "loc2"),
        ]
        result = ValidationResult.from_issues(issues)
        assert result.is_valid is False

    def test_issues_sorted_errors_first(self) -> None:
        issues = [
            ValidationIssue("WARN1", "warning", "warning", "loc1"),
            ValidationIssue("ERR1", "error", "error", "loc2"),
            ValidationIssue("ERR2", "error", "error", "loc1"),
        ]
        result = ValidationResult.from_issues(issues)
        assert result.issues[0].code == "ERR1"
        assert result.issues[1].code == "ERR2"
        assert result.issues[2].code == "WARN1"


class TestBuildDefaultValidationChain:
    """Tests for build_default_validation_chain."""

    def test_chain_runs_all_validators(self) -> None:
        chain = build_default_validation_chain()
        ep = _valid_episode_ir()
        issues = chain.validate(ep, available_assets=_valid_assets())
        assert issues == []

    def test_chain_collects_all_errors(self) -> None:
        chain = build_default_validation_chain()
        # Episode with multiple violations
        ep = EpisodeIR(
            episode_id="",
            title="Test",
            style_pack_id="pack1",
            width=1280,
            height=720,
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
                                    duration_sec=1.0,
                                    background_id="bg1",
                                    camera=CameraMotionIR(pan_x=1.0, pan_y=1.0),
                                    dialogue=(
                                        DialogueLineIR(
                                            speaker_id="sp1",
                                            text="x" * 600,
                                            pose_id="pose1",
                                        ),
                                    ),
                                    overlays=(
                                        OverlayIR(overlay_type="thought_cloud", text="x" * 250),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        issues = chain.validate(ep, available_assets=frozenset())
        # Should have errors from all 4 validators
        codes = {i.code for i in issues}
        assert "INVALID_SCHEMA" in codes
        assert "MISSING_ASSET" in codes
        assert "DURATION_OUT_OF_RANGE" in codes
        assert "CAMERA_PAN_OUT_OF_BOUNDS" in codes
        assert "OVERLAY_TEXT_TOO_LONG" in codes
        assert "DIALOGUE_TOO_LONG" in codes


class TestRunValidationChain:
    """Tests for run_validation_chain helper."""

    def test_returns_validation_result(self) -> None:
        result = run_validation_chain(_valid_episode_ir(), available_assets=_valid_assets())
        assert isinstance(result, ValidationResult)
        assert result.is_valid is True

    def test_custom_chain_used(self) -> None:
        custom_chain = SchemaValidator().set_next(AssetExistsValidator())
        result = run_validation_chain(
            _valid_episode_ir(),
            available_assets=_valid_assets(),
            chain=custom_chain,
        )
        assert isinstance(result, ValidationResult)

    def test_duration_budget_params_passed(self) -> None:
        chain = build_default_validation_chain(min_duration_sec=10.0, max_duration_sec=100.0)
        ep = _valid_episode_ir()  # 5 seconds duration
        issues = chain.validate(ep, available_assets=_valid_assets())
        assert any(i.code == "DURATION_OUT_OF_RANGE" for i in issues)