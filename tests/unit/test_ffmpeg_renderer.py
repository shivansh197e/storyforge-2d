"""Unit and opt-in environment smoke tests for the FFmpeg render backend."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from storyforge.domain.errors import RenderBackendError
from storyforge.domain.protocols import RenderChunkResult
from storyforge.infrastructure.ffmpeg_renderer import PythonFFmpegRenderer
from storyforge.infrastructure.image_adapters import ProceduralImageAdapter
from storyforge.infrastructure.voice_adapters import SilentWavTTSAdapter


def _completed(
    command: list[str],
    *,
    returncode: int = 0,
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, returncode, stdout="", stderr=stderr)


def _scene_ir(
    background_id: str = "background",
    *,
    pose_id: str | None = None,
    second_background_id: str | None = None,
) -> dict[str, object]:
    dialogue: list[dict[str, object]] = []
    if pose_id is not None:
        dialogue.append(
            {
                "speaker_id": "narrator",
                "text": "A line of dialogue",
                "pose_id": pose_id,
            }
        )
    shots: list[dict[str, object]] = [
        {
            "shot_id": "shot-1",
            "duration_sec": 1.25,
            "background_id": background_id,
            "dialogue": dialogue,
            "camera": {"zoom_start": 1.0, "zoom_end": 1.1},
        }
    ]
    if second_background_id is not None:
        shots.append(
            {
                "shot_id": "shot-2",
                "duration_sec": 0.75,
                "background_id": second_background_id,
            }
        )
    return {"scene_id": "scene-1", "shots": shots}


def _create_assets(assets_dir: Path, *asset_ids: str) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    for asset_id in asset_ids:
        (assets_dir / f"{asset_id}.png").write_bytes(b"test-png")


class TestPythonFFmpegRenderer:
    @pytest.mark.parametrize("video_codec", ["libx264", "h264_nvenc"])
    def test_render_builds_ken_burns_and_returns_exact_result(
        self,
        video_codec: str,
        tmp_path: Path,
    ) -> None:
        assets_dir = tmp_path / "assets"
        _create_assets(assets_dir, "background", "second-background")
        commands: list[list[str]] = []
        runner_options: list[dict[str, object]] = []

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            runner_options.append(kwargs)
            return _completed(command)

        renderer = PythonFFmpegRenderer(
            assets_dir=assets_dir,
            video_codec=video_codec,
            width=640,
            height=360,
            runner=fake_runner,
        )
        output_path = tmp_path / "rendered" / "chunk.mp4"
        result = renderer.render_scene_chunk(
            _scene_ir(second_background_id="second-background"),
            output_path=output_path,
        )

        assert result == RenderChunkResult(
            chunk_path=output_path,
            duration_ms=2000,
            frame_count=48,
            metadata={
                "scene_id": "scene-1",
                "codec": video_codec,
                "fps": 24,
                "shot_count": 2,
            },
        )
        assert output_path.parent.is_dir()
        assert runner_options == [{"capture_output": True, "text": True, "check": False}]
        command = commands[0]
        filter_graph = command[command.index("-filter_complex") + 1]
        assert "zoompan" in filter_graph
        assert "1.0+(1.1-1.0)*on/48" in filter_graph
        assert "d=48" in filter_graph
        assert "s=640x360" in filter_graph
        assert "fps=24" in filter_graph
        assert command[command.index("-map") + 1] == "[bg]"
        assert command[command.index("-t") + 1] == "2.000"
        assert command[command.index("-c:v") + 1] == video_codec
        assert command[-1] == str(output_path)

    def test_render_adds_existing_dialogue_pose_overlay(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        _create_assets(assets_dir, "background", "hero")
        commands: list[list[str]] = []

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return _completed(command)

        renderer = PythonFFmpegRenderer(assets_dir=assets_dir, runner=fake_runner)
        renderer.render_scene_chunk(
            _scene_ir(pose_id="hero"),
            output_path=tmp_path / "chunk.mp4",
        )

        command = commands[0]
        assert command[2:10] == [
            "-loop",
            "1",
            "-i",
            str((assets_dir / "background.png").resolve()),
            "-loop",
            "1",
            "-i",
            str((assets_dir / "hero.png").resolve()),
        ]
        filter_graph = command[command.index("-filter_complex") + 1]
        assert "[bg][1:v]overlay=(W-w)/2:H-h+abs(sin(t*6))*8[vout]" in filter_graph
        assert command[command.index("-map") + 1] == "[vout]"

    def test_render_without_safe_existing_pose_maps_background(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        _create_assets(assets_dir, "background")
        commands: list[list[str]] = []

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return _completed(command)

        renderer = PythonFFmpegRenderer(assets_dir=assets_dir, runner=fake_runner)
        renderer.render_scene_chunk(
            _scene_ir(pose_id="../missing"),
            output_path=tmp_path / "chunk.mp4",
        )

        command = commands[0]
        assert "overlay" not in command[command.index("-filter_complex") + 1]
        assert command[command.index("-map") + 1] == "[bg]"

    @pytest.mark.parametrize("scene_ir", [{}, {"scene_id": "invalid", "shots": []}])
    def test_invalid_scene_ir_raises_render_error(
        self,
        scene_ir: dict[str, object],
        tmp_path: Path,
    ) -> None:
        renderer = PythonFFmpegRenderer(assets_dir=tmp_path)
        with pytest.raises(RenderBackendError) as exc_info:
            renderer.render_scene_chunk(scene_ir, output_path=tmp_path / "chunk.mp4")
        assert exc_info.value.provider == "ffmpeg_renderer"

    def test_missing_background_raises_render_error(self, tmp_path: Path) -> None:
        renderer = PythonFFmpegRenderer(assets_dir=tmp_path / "assets")
        with pytest.raises(RenderBackendError, match="Asset not found"):
            renderer.render_scene_chunk(
                _scene_ir(),
                output_path=tmp_path / "chunk.mp4",
            )

    def test_every_shot_background_is_verified(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        _create_assets(assets_dir, "background")
        renderer = PythonFFmpegRenderer(assets_dir=assets_dir)
        with pytest.raises(RenderBackendError, match="second-background"):
            renderer.render_scene_chunk(
                _scene_ir(second_background_id="second-background"),
                output_path=tmp_path / "chunk.mp4",
            )

    @pytest.mark.parametrize(
        "asset_id",
        ["../secret", "nested/background", "nested\\background", ""],
    )
    def test_unsafe_background_ids_raise_render_error(
        self,
        asset_id: str,
        tmp_path: Path,
    ) -> None:
        assets_dir = tmp_path / "assets"
        _create_assets(assets_dir, "background")
        renderer = PythonFFmpegRenderer(assets_dir=assets_dir)
        with pytest.raises(RenderBackendError, match="Invalid asset ID"):
            renderer.render_scene_chunk(
                _scene_ir(background_id=asset_id),
                output_path=tmp_path / "chunk.mp4",
            )

    def test_absolute_background_id_raises_render_error(self, tmp_path: Path) -> None:
        renderer = PythonFFmpegRenderer(assets_dir=tmp_path / "assets")
        with pytest.raises(RenderBackendError, match="Invalid asset ID"):
            renderer.render_scene_chunk(
                _scene_ir(background_id=str((tmp_path / "background").resolve())),
                output_path=tmp_path / "chunk.mp4",
            )

    def test_missing_ffmpeg_binary_raises_render_error(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        _create_assets(assets_dir, "background")

        def missing_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError(command[0])

        renderer = PythonFFmpegRenderer(assets_dir=assets_dir, runner=missing_runner)
        with pytest.raises(RenderBackendError, match="executable not found"):
            renderer.render_scene_chunk(
                _scene_ir(),
                output_path=tmp_path / "chunk.mp4",
            )

    def test_nonzero_ffmpeg_exit_raises_render_error(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        _create_assets(assets_dir, "background")

        def failed_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            return _completed(command, returncode=1, stderr="invalid filter")

        renderer = PythonFFmpegRenderer(assets_dir=assets_dir, runner=failed_runner)
        with pytest.raises(RenderBackendError, match="invalid filter"):
            renderer.render_scene_chunk(
                _scene_ir(),
                output_path=tmp_path / "chunk.mp4",
            )

    @pytest.mark.parametrize(
        ("option", "value"),
        [("fps", 0), ("width", 0), ("height", -1)],
    )
    def test_invalid_render_dimensions_or_fps(
        self,
        option: str,
        value: int,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(ValueError, match="must be positive"):
            PythonFFmpegRenderer(assets_dir=tmp_path, **{option: value})

    def test_mux_writes_concat_list_applies_loudnorm_and_cleans_up(
        self,
        tmp_path: Path,
    ) -> None:
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        first_chunk = tmp_path / "first.mp4"
        second_chunk = tmp_path / "second.mp4"
        master_audio = tmp_path / "master.wav"
        first_chunk.write_bytes(b"first-chunk")
        second_chunk.write_bytes(b"second-chunk")
        master_audio.write_bytes(b"master-audio")
        commands: list[list[str]] = []
        concat_contents: list[str] = []

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            concat_path = Path(command[command.index("-i") + 1])
            concat_contents.append(concat_path.read_text(encoding="utf-8"))
            return _completed(command)

        renderer = PythonFFmpegRenderer(assets_dir=assets_dir, runner=fake_runner)
        output_path = tmp_path / "output" / "master.mp4"
        result = renderer.mux_master_video(
            (first_chunk, second_chunk),
            master_audio=master_audio,
            output_path=output_path,
        )

        assert result == output_path
        concat_path = output_path.parent / ".master.concat.txt"
        assert not concat_path.exists()
        assert concat_contents == [
            f"file '{first_chunk.resolve().as_posix()}'\n"
            f"file '{second_chunk.resolve().as_posix()}'\n"
        ]
        command = commands[0]
        assert command == [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_path),
            "-i",
            str(master_audio),
            "-filter_complex",
            "[1:a]loudnorm=I=-14.0:TP=-1.0:LRA=11:print_format=summary[aout]",
            "-map",
            "0:v",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-shortest",
            str(output_path),
        ]

    def test_mux_cleans_concat_list_on_ffmpeg_failure(self, tmp_path: Path) -> None:
        chunk_path = tmp_path / "chunk.mp4"
        master_audio = tmp_path / "master.wav"
        chunk_path.write_bytes(b"chunk")
        master_audio.write_bytes(b"audio")

        def failed_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            return _completed(command, returncode=1, stderr="mux failed")

        renderer = PythonFFmpegRenderer(assets_dir=tmp_path, runner=failed_runner)
        output_path = tmp_path / "master.mp4"
        with pytest.raises(RenderBackendError, match="mux failed"):
            renderer.mux_master_video(
                (chunk_path,),
                master_audio=master_audio,
                output_path=output_path,
            )
        assert not (tmp_path / ".master.concat.txt").exists()

    def test_mux_rejects_empty_chunks(self, tmp_path: Path) -> None:
        renderer = PythonFFmpegRenderer(assets_dir=tmp_path)
        with pytest.raises(RenderBackendError, match="At least one"):
            renderer.mux_master_video(
                (),
                master_audio=tmp_path / "master.wav",
                output_path=tmp_path / "master.mp4",
            )

    def test_mux_rejects_missing_chunk(self, tmp_path: Path) -> None:
        master_audio = tmp_path / "master.wav"
        master_audio.write_bytes(b"audio")
        renderer = PythonFFmpegRenderer(assets_dir=tmp_path)
        with pytest.raises(RenderBackendError, match="Every video chunk"):
            renderer.mux_master_video(
                (tmp_path / "missing.mp4",),
                master_audio=master_audio,
                output_path=tmp_path / "master.mp4",
            )

    def test_mux_rejects_missing_master_audio(self, tmp_path: Path) -> None:
        chunk_path = tmp_path / "chunk.mp4"
        chunk_path.write_bytes(b"chunk")
        renderer = PythonFFmpegRenderer(assets_dir=tmp_path)
        with pytest.raises(RenderBackendError, match="Master audio"):
            renderer.mux_master_video(
                (chunk_path,),
                master_audio=tmp_path / "missing.wav",
                output_path=tmp_path / "master.mp4",
            )


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_real_ffmpeg_render_and_mux_smoke(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    images = ProceduralImageAdapter()
    images.generate_background(
        "Simple geometric background",
        width=320,
        height=180,
        output_path=assets_dir / "background.png",
    )
    images.generate_pose_sheet(
        "Simple geometric character",
        poses=("hero",),
        output_dir=assets_dir,
    )
    audio = SilentWavTTSAdapter(min_duration_ms=1000).synthesize_dialogue(
        "One second",
        voice_id="offline",
        output_path=tmp_path / "master.wav",
    )
    renderer = PythonFFmpegRenderer(
        assets_dir=assets_dir,
        width=320,
        height=180,
        fps=12,
    )
    scene_ir = _scene_ir(pose_id="hero")
    scene_ir["shots"] = [
        {
            "shot_id": "shot-1",
            "duration_sec": 1.0,
            "background_id": "background",
            "dialogue": [
                {"speaker_id": "narrator", "text": "Hello", "pose_id": "hero"}
            ],
        }
    ]

    chunk = renderer.render_scene_chunk(scene_ir, output_path=tmp_path / "chunk.mp4")
    master_path = renderer.mux_master_video(
        (chunk.chunk_path,),
        master_audio=audio.audio_path,
        output_path=tmp_path / "master.mp4",
    )

    assert master_path.is_file()
    assert master_path.stat().st_size > 1000
