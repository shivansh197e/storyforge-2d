"""Native AniCraft 0.3.0 CLI render backend with editable .anicraft output."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from pathlib import Path

from storyforge.domain.errors import StudioPluginError
from storyforge.domain.protocols import IRenderBackend, RenderChunkResult
from storyforge.infrastructure.ffmpeg_renderer import PythonFFmpegRenderer

_PROVIDER = "anicraft"


def detect_anicraft_cli(explicit_path: Path | None = None) -> Path | None:
    """Locate the anicraft-cli executable across explicit, env, PATH, and ArtCraft paths."""
    if explicit_path is not None and explicit_path.is_file():
        return explicit_path

    env_path = os.getenv("ANICRAFT_CLI_PATH", "").strip()
    if env_path:
        candidate = Path(env_path)
        if candidate.is_file():
            return candidate

    which_path = shutil.which("anicraft-cli")
    if which_path:
        return Path(which_path)

    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    if local_app_data:
        win_path = Path(local_app_data) / "Programs" / "ArtCraft" / "AniCraft" / "anicraft-cli.exe"
        if win_path.is_file():
            return win_path

    return None


def _as_float(value: object, default: float) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return default


def _extract_shots(scene_ir: dict[str, object]) -> list[Mapping[str, object]]:
    raw_shots = scene_ir.get("shots", [])
    if not isinstance(raw_shots, (list, tuple)) or not raw_shots:
        raise StudioPluginError(
            "Scene IR must contain at least one shot.",
            provider=_PROVIDER,
            retryable=False,
        )
    shots: list[Mapping[str, object]] = []
    for item in raw_shots:
        if not isinstance(item, Mapping):
            raise StudioPluginError(
                "Each shot in scene IR must be a mapping.",
                provider=_PROVIDER,
                retryable=False,
            )
        shots.append(item)
    return shots


class AniCraftRenderBackend(IRenderBackend):
    """Render scene IR via anicraft-cli 0.3.0 and mux audio through FFmpeg."""

    def __init__(
        self,
        *,
        cli_path: Path,
        assets_dir: Path,
        width: int = 1920,
        height: int = 1080,
        fps: int = 24,
        fallback_muxer: IRenderBackend | None = None,
    ) -> None:
        if fps <= 0 or width <= 0 or height <= 0:
            raise ValueError("fps, width, and height must be positive")
        self._cli_path = cli_path
        self._assets_dir = assets_dir
        self._width = width
        self._height = height
        self._fps = fps
        self._fallback_muxer = fallback_muxer

    def build_scene_commands(
        self,
        scene_ir: dict[str, object],
        *,
        output_video_path: Path,
    ) -> list[dict[str, object]]:
        """Compile scene IR into an ordered anicraft-cli 0.3.0 command script."""
        shots = _extract_shots(scene_ir)
        commands: list[dict[str, object]] = [{"cmd": "camera.add", "params": {}}]
        frame_cursor = 0
        for shot in shots:
            shot_cmds, shot_frames = self._build_shot_commands(shot, frame_cursor)
            commands.extend(shot_cmds)
            frame_cursor += shot_frames
        commands.append(
            {
                "cmd": "file.export_video",
                "params": {
                    "path": str(output_video_path.resolve()),
                    "audio": False,
                    "confirm": True,
                },
            }
        )
        return commands

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        """Create an editable .anicraft project, run commands, and export video."""
        shots = _extract_shots(scene_ir)
        commands = self.build_scene_commands(scene_ir, output_video_path=output_path)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        project_path = output_path.with_suffix(".anicraft")
        script_path = output_path.with_suffix(".anicraft_cmds.json")

        self._run_cli(
            [
                str(self._cli_path),
                "new",
                "--out",
                str(project_path),
                "--width",
                str(self._width),
                "--height",
                str(self._height),
                "--fps",
                str(self._fps),
            ]
        )
        script_path.write_text(json.dumps(commands, indent=2), encoding="utf-8")
        self._run_cli(
            [
                str(self._cli_path),
                "run",
                str(project_path),
                str(script_path),
                "--save",
                str(project_path),
                "--in-place",
            ]
        )

        total_frames = sum(
            max(1, round(_as_float(shot.get("duration_sec"), 1.0) * self._fps))
            for shot in shots
        )
        total_ms = round(sum(_as_float(shot.get("duration_sec"), 1.0) for shot in shots) * 1000)
        return RenderChunkResult(
            chunk_path=output_path,
            duration_ms=total_ms,
            frame_count=total_frames,
            metadata={"backend": _PROVIDER, "project_path": str(project_path)},
        )

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        """Mux mastered -14 LUFS audio via FFmpeg and copy editable .anicraft sidecar."""
        muxer = self._fallback_muxer or PythonFFmpegRenderer(assets_dir=self._assets_dir)
        result_path = muxer.mux_master_video(
            chunk_paths,
            master_audio=master_audio,
            output_path=output_path,
        )
        if chunk_paths:
            source_project = chunk_paths[0].with_suffix(".anicraft")
            if source_project.is_file():
                target_project = output_path.with_suffix(".anicraft")
                target_project.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_project, target_project)
        return result_path

    def _build_shot_commands(
        self,
        shot: Mapping[str, object],
        frame_cursor: int,
    ) -> tuple[list[dict[str, object]], int]:
        shot_frames = max(1, round(_as_float(shot.get("duration_sec"), 1.0) * self._fps))
        cmds: list[dict[str, object]] = []

        bg_id = shot.get("background_id")
        bg_path = self._resolve_background(str(bg_id) if bg_id is not None else "")
        if bg_path is not None:
            cmds.append(
                {
                    "cmd": "file.import",
                    "params": {
                        "path": str(bg_path.resolve()),
                        "x": 0,
                        "y": 0,
                        "layer": "new",
                    },
                }
            )
            cmds.append({"cmd": "layer.set_depth", "params": {"depth": 400}})

        for pose_path in self._resolve_shot_poses(shot):
            cmds.append(
                {
                    "cmd": "file.import",
                    "params": {
                        "path": str(pose_path.resolve()),
                        "cx": self._width // 2,
                        "cy": int(self._height * 0.62),
                        "layer": "new",
                    },
                }
            )
            cmds.append({"cmd": "layer.set_depth", "params": {"depth": 0}})

        raw_camera = shot.get("camera")
        camera = raw_camera if isinstance(raw_camera, Mapping) else {}
        zoom_start = _as_float(camera.get("zoom_start"), 1.0)
        zoom_end = _as_float(camera.get("zoom_end"), 1.06)
        cmds.append(
            {
                "cmd": "camera.set",
                "params": {"zoom": round(zoom_start * 100.0, 2), "frame": frame_cursor},
            }
        )
        if shot_frames > 1:
            cmds.append(
                {
                    "cmd": "timeline.insert_frame",
                    "params": {"all_layers": True, "count": shot_frames - 1},
                }
            )
            cmds.append(
                {
                    "cmd": "camera.set",
                    "params": {
                        "zoom": round(zoom_end * 100.0, 2),
                        "frame": frame_cursor + shot_frames - 1,
                    },
                }
            )
        return cmds, shot_frames

    def _safe_asset(
        self,
        stem: str,
        extensions: tuple[str, ...] = (".svg", ".png"),
    ) -> Path | None:
        if (
            not stem
            or Path(stem).is_absolute()
            or any(token in stem for token in ("..", "/", "\\"))
        ):
            return None
        root = self._assets_dir.resolve()
        for ext in extensions:
            candidate = (self._assets_dir / f"{stem}{ext}").resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                return candidate
        return None

    def _safe_png(self, stem: str) -> Path | None:
        return self._safe_asset(stem, extensions=(".png",))

    def _resolve_background(self, background_id: str) -> Path | None:
        exact = self._safe_asset(background_id, extensions=(".svg", ".png"))
        if exact is not None:
            return exact
        if self._assets_dir.is_dir():
            for pattern in ("*.svg", "*.png"):
                for path in sorted(self._assets_dir.glob(pattern)):
                    if path.is_file():
                        return path
        return None

    def _resolve_shot_poses(self, shot: Mapping[str, object]) -> list[Path]:
        raw_dialogue = shot.get("dialogue", [])
        if not isinstance(raw_dialogue, (list, tuple)):
            return []
        poses: list[Path] = []
        for entry in raw_dialogue:
            if not isinstance(entry, Mapping):
                continue
            speaker = str(entry.get("speaker_id") or "")
            pose = str(entry.get("pose_id") or "")
            for stem in (f"{speaker}_{pose}", speaker, pose, "pose_neutral"):
                found = self._safe_png(stem)
                if found is not None:
                    poses.append(found)
                    break
        return poses

    def _run_cli(self, command: list[str]) -> None:
        try:
            completed = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
                timeout=300,
            )
        except (subprocess.TimeoutExpired, OSError) as err:
            raise StudioPluginError(
                f"AniCraft CLI execution failed: {err}",
                provider=_PROVIDER,
                retryable=False,
            ) from err
        if completed.returncode != 0:
            stderr = (completed.stderr or "").strip() or "unknown error"
            raise StudioPluginError(
                f"AniCraft CLI failed (exit {completed.returncode}): {stderr}",
                provider=_PROVIDER,
                retryable=False,
            )
