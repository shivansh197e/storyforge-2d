"""Tests for Step Builders and FFmpeg Filter Graph Builder."""
from __future__ import annotations

import pytest

from storyforge.application.builders import (
    EpisodeIRStepBuilder,
    FFmpegFilterGraphBuilder,
)
from storyforge.domain.ir import (
    AudioMixConfig,
    EpisodeIR,
    SceneIR,
    ShotIR,
)


class TestEpisodeIRStepBuilder:
    """Tests for EpisodeIRStepBuilder."""

    def test_happy_path_minimal(self) -> None:
        """Build minimal valid EpisodeIR."""
        builder = EpisodeIRStepBuilder()
        episode = (
            builder.with_meta("ep1", "Test Episode", "pack1")
            .add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(
                            ShotIR(
                                shot_id="s1",
                                duration_sec=5.0,
                                background_id="bg1",
                            ),
                        ),
                    ),
                ],
            )
            .build()
        )
        assert isinstance(episode, EpisodeIR)
        assert episode.episode_id == "ep1"
        assert episode.title == "Test Episode"
        assert episode.style_pack_id == "pack1"
        assert len(episode.acts) == 1

    def test_with_audio_mix(self) -> None:
        """Custom audio mix is preserved."""
        audio_mix = AudioMixConfig(target_lufs=-16.0, bgm_duck_db=-20.0)
        builder = EpisodeIRStepBuilder()
        episode = (
            builder.with_meta("ep1", "Test", "pack1")
            .with_audio_mix(audio_mix)
            .add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(ShotIR(shot_id="s1", duration_sec=5.0, background_id="bg1"),),
                    ),
                ],
            )
            .build()
        )
        assert episode.audio_mix.target_lufs == -16.0
        assert episode.audio_mix.bgm_duck_db == -20.0

    def test_missing_episode_id_raises(self) -> None:
        """Missing episode_id raises ValueError."""
        builder = EpisodeIRStepBuilder()
        with pytest.raises(ValueError, match="episode_id is required"):
            builder.with_meta("", "Test", "pack1").add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(ShotIR(shot_id="s1", duration_sec=5.0, background_id="bg1"),),
                    ),
                ],
            ).build()

    def test_missing_title_raises(self) -> None:
        """Missing title raises ValueError."""
        builder = EpisodeIRStepBuilder()
        with pytest.raises(ValueError, match="title is required"):
            builder.with_meta("ep1", "", "pack1").add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(ShotIR(shot_id="s1", duration_sec=5.0, background_id="bg1"),),
                    ),
                ],
            ).build()

    def test_missing_style_pack_id_raises(self) -> None:
        """Missing style_pack_id raises ValueError."""
        builder = EpisodeIRStepBuilder()
        with pytest.raises(ValueError, match="style_pack_id is required"):
            builder.with_meta("ep1", "Test", "").add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(ShotIR(shot_id="s1", duration_sec=5.0, background_id="bg1"),),
                    ),
                ],
            ).build()

    def test_missing_acts_raises(self) -> None:
        """Missing acts raises ValueError."""
        builder = EpisodeIRStepBuilder()
        with pytest.raises(ValueError, match="at least one act is required"):
            builder.with_meta("ep1", "Test", "pack1").build()

    def test_fps_defaults_to_24(self) -> None:
        """FPS defaults to 24 when not specified."""
        builder = EpisodeIRStepBuilder()
        episode = (
            builder.with_meta("ep1", "Test", "pack1")
            .add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(ShotIR(shot_id="s1", duration_sec=5.0, background_id="bg1"),),
                    ),
                ],
            )
            .build()
        )
        assert episode.fps == 24

    def test_fps_can_be_30(self) -> None:
        """FPS can be set to 30."""
        builder = EpisodeIRStepBuilder()
        episode = (
            builder.with_meta("ep1", "Test", "pack1", fps=30)
            .add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(ShotIR(shot_id="s1", duration_sec=5.0, background_id="bg1"),),
                    ),
                ],
            )
            .build()
        )
        assert episode.fps == 30

    def test_multiple_acts_and_scenes(self) -> None:
        """Multiple acts and scenes are preserved in order."""
        builder = EpisodeIRStepBuilder()
        episode = (
            builder.with_meta("ep1", "Test", "pack1")
            .add_act(
                1,
                "Act 1",
                [
                    SceneIR(
                        scene_id="sc1",
                        shots=(ShotIR(shot_id="s1", duration_sec=5.0, background_id="bg1"),),
                    ),
                    SceneIR(
                        scene_id="sc2",
                        shots=(ShotIR(shot_id="s2", duration_sec=3.0, background_id="bg2"),),
                    ),
                ],
            )
            .add_act(
                2,
                "Act 2",
                [
                    SceneIR(
                        scene_id="sc3",
                        shots=(ShotIR(shot_id="s3", duration_sec=4.0, background_id="bg3"),),
                    ),
                ],
            )
            .build()
        )
        assert len(episode.acts) == 2
        assert len(episode.acts[0].scenes) == 2
        assert len(episode.acts[1].scenes) == 1


class TestFFmpegFilterGraphBuilder:
    """Tests for FFmpegFilterGraphBuilder."""

    def test_ken_burns_basic(self) -> None:
        """Basic Ken Burns filter produces expected string."""
        builder = FFmpegFilterGraphBuilder()
        graph = builder.add_ken_burns(
            "v0", "v1", width=1920, height=1080, fps=24, duration_sec=5.0
        ).build()
        assert "zoompan" in graph
        assert "1920x1080" in graph
        assert "fps=24" in graph
        assert "[v0]" in graph
        assert "[v1]" in graph

    def test_ken_burns_auto_label(self) -> None:
        """Auto-generated output label works."""
        builder = FFmpegFilterGraphBuilder()
        graph = builder.add_ken_burns("v0").build()
        assert "[v1]" in graph  # Auto label

    def test_overlay_basic(self) -> None:
        """Basic overlay filter produces expected string."""
        builder = FFmpegFilterGraphBuilder()
        graph = builder.add_overlay("v0", "v1", "v2", x=100, y=200).build()
        assert "overlay=100:200" in graph
        assert "[v0][v1]" in graph
        assert "[v2]" in graph

    def test_overlay_auto_label(self) -> None:
        """Auto-generated output label works for overlay."""
        builder = FFmpegFilterGraphBuilder()
        graph = builder.add_overlay("v0", "v1").build()
        assert "[v1]" in graph  # Auto label (first call -> v1)

    def test_loudnorm_basic(self) -> None:
        """Basic loudnorm filter produces expected string."""
        builder = FFmpegFilterGraphBuilder()
        graph = builder.add_loudnorm(
            "v0", "v1", target_lufs=-14.0, true_peak=-1.0
        ).build()
        assert "loudnorm" in graph
        assert "I=-14.0" in graph
        assert "TP=-1.0" in graph
        assert "[v0]" in graph
        assert "[v1]" in graph

    def test_chained_filters(self) -> None:
        """Multiple filters are joined with semicolon."""
        builder = FFmpegFilterGraphBuilder()
        graph = (
            builder.add_ken_burns("v0", "v1")
            .add_overlay("v1", "v2", "v3")
            .add_loudnorm("v3", "v4")
            .build()
        )
        parts = graph.split(";")
        assert len(parts) == 3
        assert "zoompan" in parts[0]
        assert "overlay" in parts[1]
        assert "loudnorm" in parts[2]

    def test_empty_build_raises(self) -> None:
        """Building empty graph raises ValueError."""
        builder = FFmpegFilterGraphBuilder()
        with pytest.raises(ValueError, match="filter graph is empty"):
            builder.build()

    def test_deterministic_output(self) -> None:
        """Same operations produce identical output."""
        builder1 = FFmpegFilterGraphBuilder()
        graph1 = builder1.add_ken_burns(
            "v0", "v1", width=1920, height=1080, fps=24, duration_sec=5.0
        ).build()

        builder2 = FFmpegFilterGraphBuilder()
        graph2 = builder2.add_ken_burns(
            "v0", "v1", width=1920, height=1080, fps=24, duration_sec=5.0
        ).build()

        assert graph1 == graph2