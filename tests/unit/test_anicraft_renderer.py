"""Tests for the native AniCraft 0.3.0 render backend and CLI detection."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from PIL import Image

from storyforge.domain.errors import StudioPluginError
from storyforge.domain.protocols import IRenderBackend, RenderChunkResult
from storyforge.infrastructure import anicraft_renderer
from storyforge.infrastructure.anicraft_renderer import (
    AniCraftRenderBackend,
    detect_anicraft_cli,
)
from storyforge.presentation.factory import _select_render_backend


class _FakeMuxer(IRenderBackend):
    def __init__(self) -> None:
        self.called = False

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        raise NotImplementedError

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        self.called = True
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"muxed-mp4")
        return output_path


def _make_png(path: Path, size: tuple[int, int] = (320, 180), color: str = "#334455") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", size, color).save(path)


def test_detect_anicraft_cli_precedence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    explicit = tmp_path / "explicit.exe"
    env_cli = tmp_path / "env.exe"
    path_cli = tmp_path / "path.exe"
    for p in (explicit, env_cli, path_cli):
        p.write_text("", encoding="utf-8")

    monkeypatch.setenv("ANICRAFT_CLI_PATH", str(env_cli))
    monkeypatch.setattr(anicraft_renderer.shutil, "which", lambda _name: str(path_cli))
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "no_local"))

    assert detect_anicraft_cli(explicit) == explicit
    assert detect_anicraft_cli() == env_cli

    monkeypatch.delenv("ANICRAFT_CLI_PATH")
    assert detect_anicraft_cli() == path_cli

    monkeypatch.setattr(anicraft_renderer.shutil, "which", lambda _name: None)
    assert detect_anicraft_cli() is None


def test_build_scene_commands_and_empty_shots_error(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    _make_png(assets_dir / "room.png")
    _make_png(assets_dir / "host_wave.png", size=(64, 64), color="#ff8800")

    backend = AniCraftRenderBackend(
        cli_path=tmp_path / "anicraft-cli",
        assets_dir=assets_dir,
        width=640,
        height=360,
        fps=12,
    )
    out_video = tmp_path / "out" / "chunk.mp4"
    commands = backend.build_scene_commands(
        {
            "scene_id": "sc1",
            "shots": [
                {
                    "shot_id": "sh1",
                    "duration_sec": 1.0,
                    "background_id": "room",
                    "camera": {"zoom_start": 1.0, "zoom_end": 1.1},
                    "dialogue": [{"speaker_id": "host", "pose_id": "wave", "text": "Hi"}],
                }
            ],
        },
        output_video_path=out_video,
    )

    names = [c["cmd"] for c in commands]
    assert names == [
        "camera.add",
        "file.import",
        "layer.set_depth",
        "file.import",
        "layer.set_depth",
        "camera.set",
        "timeline.insert_frame",
        "camera.set",
        "file.export_video",
    ]
    assert commands[2]["params"] == {"depth": 400}
    assert commands[4]["params"] == {"depth": 0}
    assert commands[5]["params"] == {"zoom": 100.0, "frame": 0}
    assert commands[6]["params"] == {"all_layers": True, "count": 11}
    assert commands[7]["params"] == {"zoom": 110.0, "frame": 11}
    assert commands[-1]["params"] == {
        "path": str(out_video.resolve()),
        "audio": False,
        "confirm": True,
    }

    with pytest.raises(StudioPluginError, match="at least one shot"):
        backend.build_scene_commands(
            {"scene_id": "empty", "shots": []},
            output_video_path=out_video,
        )


def test_render_scene_chunk_mocked_success_and_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assets_dir = tmp_path / "assets"
    _make_png(assets_dir / "bg.png")
    backend = AniCraftRenderBackend(
        cli_path=tmp_path / "anicraft-cli",
        assets_dir=assets_dir,
        width=320,
        height=180,
        fps=12,
    )
    scene_ir: dict[str, object] = {
        "scene_id": "s1",
        "shots": [{"shot_id": "sh1", "duration_sec": 0.5, "background_id": "bg"}],
    }
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        if cmd[1] == "new":
            out_idx = cmd.index("--out") + 1
            Path(cmd[out_idx]).write_text("{}", encoding="utf-8")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(anicraft_renderer.subprocess, "run", fake_run)
    chunk_path = tmp_path / "chunks" / "0000_s1.mp4"
    result = backend.render_scene_chunk(scene_ir, output_path=chunk_path)

    assert len(calls) == 2
    assert calls[0][1] == "new"
    assert calls[1][1] == "run"
    assert result.duration_ms == 500
    assert result.frame_count == 6
    assert result.metadata["backend"] == "anicraft"
    project_path = chunk_path.with_suffix(".anicraft")
    assert result.metadata["project_path"] == str(project_path)
    assert project_path.is_file()
    saved_cmds = json.loads(chunk_path.with_suffix(".anicraft_cmds.json").read_text("utf-8"))
    assert saved_cmds[0]["cmd"] == "camera.add"

    def fail_run(cmd: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 2, stdout="", stderr="bad script")

    monkeypatch.setattr(anicraft_renderer.subprocess, "run", fail_run)
    with pytest.raises(StudioPluginError, match="bad script"):
        backend.render_scene_chunk(scene_ir, output_path=chunk_path)


def test_mux_master_video_copies_project_sidecar(tmp_path: Path) -> None:
    chunk = tmp_path / "chunks" / "0000_s1.mp4"
    chunk.parent.mkdir(parents=True)
    chunk.write_bytes(b"chunk")
    project = chunk.with_suffix(".anicraft")
    project.write_text('{"project": true}', encoding="utf-8")
    audio = tmp_path / "master.wav"
    audio.write_bytes(b"wav")
    out = tmp_path / "episode" / "episode.mp4"

    muxer = _FakeMuxer()
    backend = AniCraftRenderBackend(
        cli_path=tmp_path / "anicraft-cli",
        assets_dir=tmp_path / "assets",
        fallback_muxer=muxer,
    )
    returned = backend.mux_master_video((chunk,), master_audio=audio, output_path=out)
    assert returned == out
    assert muxer.called is True
    assert out.with_suffix(".anicraft").read_text(encoding="utf-8") == '{"project": true}'


def test_select_render_backend_env_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from storyforge.infrastructure.ffmpeg_renderer import PythonFFmpegRenderer
    from storyforge.presentation import factory

    fake_cli = tmp_path / "anicraft-cli"
    fake_cli.write_text("", encoding="utf-8")

    monkeypatch.setenv("STORYFORGE_RENDER_BACKEND", "ffmpeg")
    monkeypatch.setattr(factory, "detect_anicraft_cli", lambda: fake_cli)
    assert isinstance(_select_render_backend(tmp_path), PythonFFmpegRenderer)

    monkeypatch.setenv("STORYFORGE_RENDER_BACKEND", "auto")
    assert isinstance(_select_render_backend(tmp_path), AniCraftRenderBackend)
    assert isinstance(
        _select_render_backend(tmp_path, prefer_anicraft=False),
        PythonFFmpegRenderer,
    )

    monkeypatch.setenv("STORYFORGE_RENDER_BACKEND", "anicraft")
    monkeypatch.setattr(factory, "detect_anicraft_cli", lambda: None)
    with pytest.raises(StudioPluginError, match="AniCraft CLI not found"):
        _select_render_backend(tmp_path)


@pytest.mark.skipif(
    detect_anicraft_cli() is None or shutil.which("ffmpeg") is None,
    reason="anicraft-cli or ffmpeg not installed",
)
def test_real_anicraft_cli_smoke(tmp_path: Path) -> None:
    cli_path = detect_anicraft_cli()
    assert cli_path is not None
    assets_dir = tmp_path / "assets"
    _make_png(assets_dir / "demo_bg.png", size=(320, 180), color="#1a2433")
    _make_png(assets_dir / "demo_pose.png", size=(96, 128), color="#e86a33")

    backend = AniCraftRenderBackend(
        cli_path=cli_path,
        assets_dir=assets_dir,
        width=320,
        height=180,
        fps=12,
    )
    chunk_path = tmp_path / "smoke" / "chunk.mp4"
    result = backend.render_scene_chunk(
        {
            "scene_id": "smoke",
            "shots": [
                {
                    "shot_id": "sh1",
                    "duration_sec": 0.5,
                    "background_id": "demo_bg",
                    "camera": {"zoom_start": 1.0, "zoom_end": 1.05},
                    "dialogue": [{"speaker_id": "demo", "pose_id": "demo_pose", "text": "Hi"}],
                }
            ],
        },
        output_path=chunk_path,
    )
    assert result.chunk_path.is_file()
    assert result.chunk_path.stat().st_size > 0
    assert Path(str(result.metadata["project_path"])).is_file()


def test_build_scene_commands_prefers_svg_and_aligns_origin(tmp_path: Path) -> None:
    assets_dir = tmp_path / "assets"
    _make_png(assets_dir / "room.png")
    svg_path = assets_dir / "room.svg"
    svg_path.write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 360"></svg>',
        encoding="utf-8",
    )

    backend = AniCraftRenderBackend(
        cli_path=tmp_path / "anicraft-cli",
        assets_dir=assets_dir,
        width=640,
        height=360,
        fps=12,
    )
    commands = backend.build_scene_commands(
        {
            "scene_id": "sc1",
            "shots": [{"shot_id": "sh1", "duration_sec": 1.0, "background_id": "room"}],
        },
        output_video_path=tmp_path / "out.mp4",
    )
    bg_import = commands[1]
    assert bg_import == {
        "cmd": "file.import",
        "params": {"path": str(svg_path.resolve()), "x": 0, "y": 0, "layer": "new"},
    }
