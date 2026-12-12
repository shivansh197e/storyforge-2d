"""BVA/EP tests for IR models."""
from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from storyforge.domain.ir import (
    ActIR,
    AudioMixConfig,
    CameraMotionIR,
    DialogueLineIR,
    EpisodeIR,
    OverlayIR,
    SceneIR,
    ShotIR,
)


class TestAudioMixConfigBVA:
    """Boundary Value Analysis for AudioMixConfig."""

    def test_target_lufs_below_min_fail(self) -> None:
        with pytest.raises(ValidationError):
            AudioMixConfig(target_lufs=-18.1)

    def test_target_lufs_at_min_pass(self) -> None:
        cfg = AudioMixConfig(target_lufs=-18.0)
        assert cfg.target_lufs == -18.0

    def test_target_lufs_default_pass(self) -> None:
        cfg = AudioMixConfig()
        assert cfg.target_lufs == -14.0

    def test_target_lufs_at_max_pass(self) -> None:
        cfg = AudioMixConfig(target_lufs=-12.0)
        assert cfg.target_lufs == -12.0

    def test_target_lufs_above_max_fail(self) -> None:
        with pytest.raises(ValidationError):
            AudioMixConfig(target_lufs=-11.9)

    def test_true_peak_dbtp_above_limit_fail(self) -> None:
        with pytest.raises(ValidationError):
            AudioMixConfig(true_peak_dbtp=-0.5)

    def test_bgm_duck_db_below_min_fail(self) -> None:
        with pytest.raises(ValidationError):
            AudioMixConfig(bgm_duck_db=-35.1)

    def test_bgm_duck_db_at_min_pass(self) -> None:
        cfg = AudioMixConfig(bgm_duck_db=-35.0)
        assert cfg.bgm_duck_db == -35.0

    def test_bgm_duck_db_at_max_pass(self) -> None:
        cfg = AudioMixConfig(bgm_duck_db=-15.0)
        assert cfg.bgm_duck_db == -15.0

    def test_bgm_duck_db_above_max_fail(self) -> None:
        with pytest.raises(ValidationError):
            AudioMixConfig(bgm_duck_db=-14.9)


class TestCameraMotionIRBVA:
    """BVA for CameraMotionIR."""

    def test_zoom_start_below_min_fail(self) -> None:
        with pytest.raises(ValidationError):
            CameraMotionIR(zoom_start=0.49)

    def test_zoom_start_at_min_pass(self) -> None:
        cam = CameraMotionIR(zoom_start=0.5)
        assert cam.zoom_start == 0.5

    def test_zoom_start_at_max_pass(self) -> None:
        cam = CameraMotionIR(zoom_start=3.0)
        assert cam.zoom_start == 3.0

    def test_zoom_start_above_max_fail(self) -> None:
        with pytest.raises(ValidationError):
            CameraMotionIR(zoom_start=3.01)

    def test_zoom_end_bounds(self) -> None:
        with pytest.raises(ValidationError):
            CameraMotionIR(zoom_end=0.49)
        with pytest.raises(ValidationError):
            CameraMotionIR(zoom_end=3.01)
        CameraMotionIR(zoom_end=0.5)
        CameraMotionIR(zoom_end=3.0)


class TestOverlayIRBVA:
    """BVA for OverlayIR."""

    def test_opacity_below_min_fail(self) -> None:
        with pytest.raises(ValidationError):
            OverlayIR(overlay_type="none", opacity=-0.01)

    def test_opacity_at_min_pass(self) -> None:
        ov = OverlayIR(overlay_type="none", opacity=0.0)
        assert ov.opacity == 0.0

    def test_opacity_at_max_pass(self) -> None:
        ov = OverlayIR(overlay_type="none", opacity=1.0)
        assert ov.opacity == 1.0

    def test_opacity_above_max_fail(self) -> None:
        with pytest.raises(ValidationError):
            OverlayIR(overlay_type="none", opacity=1.01)


class TestShotIRBVA:
    """BVA for ShotIR."""

    def test_duration_sec_below_min_fail(self) -> None:
        with pytest.raises(ValidationError):
            ShotIR(shot_id="s1", duration_sec=0.49, background_id="bg1")

    def test_duration_sec_at_min_pass(self) -> None:
        shot = ShotIR(shot_id="s1", duration_sec=0.5, background_id="bg1")
        assert shot.duration_sec == 0.5

    def test_duration_sec_at_max_pass(self) -> None:
        shot = ShotIR(shot_id="s1", duration_sec=45.0, background_id="bg1")
        assert shot.duration_sec == 45.0

    def test_duration_sec_above_max_fail(self) -> None:
        with pytest.raises(ValidationError):
            ShotIR(shot_id="s1", duration_sec=45.01, background_id="bg1")

    def test_dialogue_text_min_length(self) -> None:
        with pytest.raises(ValidationError):
            ShotIR(
                shot_id="s1",
                duration_sec=1.0,
                background_id="bg1",
                dialogue=(DialogueLineIR(speaker_id="sp1", text="", pose_id="p1"),),
            )


class TestSceneIR:
    """EP tests for SceneIR."""

    def test_shots_min_length_fail(self) -> None:
        with pytest.raises(ValidationError):
            SceneIR(scene_id="sc1", shots=())

    def test_shots_min_length_pass(self) -> None:
        shot = ShotIR(shot_id="s1", duration_sec=1.0, background_id="bg1")
        scene = SceneIR(scene_id="sc1", shots=(shot,))
        assert len(scene.shots) == 1


class TestActIR:
    """EP tests for ActIR."""

    def test_act_number_bounds(self) -> None:
        with pytest.raises(ValidationError):
            ActIR(act_number=0, title="Act", scenes=())
        with pytest.raises(ValidationError):
            ActIR(act_number=5, title="Act", scenes=())
        shot = ShotIR(shot_id="s1", duration_sec=1.0, background_id="bg1")
        scene = SceneIR(scene_id="sc1", shots=(shot,))
        ActIR(act_number=1, title="Act", scenes=(scene,))
        ActIR(act_number=4, title="Act", scenes=(scene,))

    def test_scenes_min_length_fail(self) -> None:
        with pytest.raises(ValidationError):
            ActIR(act_number=1, title="Act", scenes=())


class TestEpisodeIRBVA:
    """BVA/EP for EpisodeIR."""

    def test_fps_valid_values(self) -> None:
        ep = EpisodeIR(
            episode_id="ep1",
            title="Test",
            style_pack_id="pack1",
            fps=24,
            acts=(
                ActIR(
                    act_number=1,
                    title="Act",
                    scenes=(
                        SceneIR(
                            scene_id="sc1",
                            shots=(
                                ShotIR(shot_id="s1", duration_sec=1.0, background_id="bg1"),
                            ),
                        ),
                    ),
                ),
            ),
        )
        assert ep.fps == 24

        ep2 = EpisodeIR(
            episode_id="ep1",
            title="Test",
            style_pack_id="pack1",
            fps=30,
            acts=ep.acts,
        )
        assert ep2.fps == 30

    def test_fps_invalid_value_fail(self) -> None:
        with pytest.raises(ValidationError):
            EpisodeIR(
                episode_id="ep1",
                title="Test",
                style_pack_id="pack1",
                fps=60,
                acts=(),
            )

    def test_viseme_override_valid(self) -> None:
        line = DialogueLineIR(
            speaker_id="sp1",
            text="Hello",
            pose_id="p1",
            viseme_override="A",
        )
        assert line.viseme_override == "A"

    def test_viseme_override_invalid_fail(self) -> None:
        with pytest.raises(ValidationError):
            DialogueLineIR(
                speaker_id="sp1",
                text="Hello",
                pose_id="p1",
                viseme_override="Z",
            )

    def test_extra_forbid_rejection(self) -> None:
        with pytest.raises(ValidationError):
            ShotIR(shot_id="s1", duration_sec=1.0, background_id="bg1", unknown_field="x")

    def test_immutability(self) -> None:
        shot = ShotIR(shot_id="s1", duration_sec=1.0, background_id="bg1")
        with pytest.raises(ValidationError):
            shot.duration_sec = 2.0

    def test_export_json_schema(self, tmp_path: Path) -> None:
        ep = EpisodeIR(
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
                                ShotIR(shot_id="s1", duration_sec=1.0, background_id="bg1"),
                            ),
                        ),
                    ),
                ),
            ),
        )
        output = tmp_path / "episode_ir.schema.json"
        ep.export_json_schema(output)
        assert output.exists()
        content = output.read_text(encoding="utf-8")
        assert "EpisodeIR" in content or "schema_version" in content