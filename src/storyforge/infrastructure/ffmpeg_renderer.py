"""FFmpeg render backend for scene chunks and normalized master videos."""
from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path

from pydantic import ValidationError

from storyforge.application.builders import FFmpegFilterGraphBuilder
from storyforge.domain.errors import RenderBackendError
from storyforge.domain.ir import SceneIR
from storyforge.domain.protocols import IRenderBackend, RenderChunkResult


class PythonFFmpegRenderer(IRenderBackend):
    """Render validated scene IR through an FFmpeg command-line process."""

    _PROVIDER = "ffmpeg_renderer"

    def __init__(
        self,
        *,
        assets_dir: Path,
        ffmpeg_bin: str = "ffmpeg",
        video_codec: str = "libx264",
        fps: int = 24,
        width: int = 1920,
        height: int = 1080,
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        if fps <= 0:
            raise ValueError("fps must be positive")
        if width <= 0:
            raise ValueError("width must be positive")
        if height <= 0:
            raise ValueError("height must be positive")
        self._assets_dir = assets_dir
        self._ffmpeg_bin = ffmpeg_bin
        self._video_codec = video_codec
        self._fps = fps
        self._width = width
        self._height = height
        self._runner = runner

    def _resolve_asset(self, asset_id: str) -> Path:
        """Resolve one safe, existing PNG identifier below the assets directory."""
        if (
            not asset_id
            or Path(asset_id).is_absolute()
            or any(token in asset_id for token in ("..", "/", "\\"))
        ):
            raise RenderBackendError(
                f"Invalid asset ID: {asset_id!r}",
                provider=self._PROVIDER,
            )
        assets_root = self._assets_dir.resolve()
        resolved = (self._assets_dir / f"{asset_id}.png").resolve()
        if not resolved.is_relative_to(assets_root) or not resolved.is_file():
            raise RenderBackendError(
                f"Asset not found or outside assets directory: {asset_id}",
                provider=self._PROVIDER,
            )
        return resolved

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        """Render a scene's total duration with a Ken Burns background."""
        try:
            scene = SceneIR.model_validate(scene_ir)
        except ValidationError as err:
            raise RenderBackendError(
                f"Invalid scene IR: {err}",
                provider=self._PROVIDER,
            ) from err

        background_paths = [self._resolve_asset(shot.background_id) for shot in scene.shots]
        first_shot = scene.shots[0]
        total_duration_sec = sum(shot.duration_sec for shot in scene.shots)
        filter_builder = FFmpegFilterGraphBuilder().add_ken_burns(
            "0:v",
            output_label="bg",
            width=self._width,
            height=self._height,
            fps=self._fps,
            duration_sec=total_duration_sec,
            zoom_start=first_shot.camera.zoom_start,
            zoom_end=first_shot.camera.zoom_end,
        )
        pose_path = self._optional_dialogue_pose(scene)
        pose_inputs: list[str] = []
        final_label = "bg"
        if pose_path is not None:
            pose_inputs = ["-loop", "1", "-i", str(pose_path)]
            filter_builder.add_overlay(
                "bg",
                "1:v",
                output_label="vout",
                x="(W-w)/2",
                y="H-h+abs(sin(t*6))*8",
            )
            final_label = "vout"
        filter_graph = filter_builder.build()

        output_path.parent.mkdir(parents=True, exist_ok=True)
        command = [
            self._ffmpeg_bin,
            "-y",
            "-loop",
            "1",
            "-i",
            str(background_paths[0]),
            *pose_inputs,
            "-filter_complex",
            filter_graph,
            "-map",
            f"[{final_label}]",
            "-t",
            f"{total_duration_sec:.3f}",
            "-c:v",
            self._video_codec,
            "-pix_fmt",
            "yuv420p",
            str(output_path),
        ]
        self._run(command)
        return RenderChunkResult(
            chunk_path=output_path,
            duration_ms=round(total_duration_sec * 1000),
            frame_count=max(1, round(total_duration_sec * self._fps)),
            metadata={
                "scene_id": scene.scene_id,
                "codec": self._video_codec,
                "fps": self._fps,
                "shot_count": len(scene.shots),
            },
        )

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        """Concatenate rendered chunks and mux loudness-normalized master audio."""
        if not chunk_paths:
            raise RenderBackendError(
                "At least one video chunk is required.",
                provider=self._PROVIDER,
            )
        if any(not path.is_file() for path in chunk_paths):
            raise RenderBackendError(
                "Every video chunk must be an existing file.",
                provider=self._PROVIDER,
            )
        if not master_audio.is_file():
            raise RenderBackendError(
                f"Master audio file not found: {master_audio}",
                provider=self._PROVIDER,
            )

        output_path.parent.mkdir(parents=True, exist_ok=True)
        concat_file = output_path.parent / f".{output_path.stem}.concat.txt"
        audio_filter = (
            FFmpegFilterGraphBuilder()
            .add_loudnorm("1:a", output_label="aout", target_lufs=-14.0, true_peak=-1.0)
            .build()
        )
        command = [
            self._ffmpeg_bin,
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_file),
            "-i",
            str(master_audio),
            "-filter_complex",
            audio_filter,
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
        try:
            concat_file.write_text(
                "".join(
                    f"file '{self._escape_concat_path(chunk_path)}'\n"
                    for chunk_path in chunk_paths
                ),
                encoding="utf-8",
            )
            self._run(command)
            return output_path
        finally:
            concat_file.unlink(missing_ok=True)

    def _optional_dialogue_pose(self, scene: SceneIR) -> Path | None:
        first_shot = scene.shots[0]
        if not first_shot.dialogue:
            return None
        try:
            return self._resolve_asset(first_shot.dialogue[0].pose_id)
        except RenderBackendError:
            return None

    def _run(self, command: list[str]) -> subprocess.CompletedProcess[str]:
        runner = self._runner or subprocess.run
        try:
            completed = runner(command, capture_output=True, text=True, check=False)
        except FileNotFoundError as err:
            raise RenderBackendError(
                f"FFmpeg executable not found: {self._ffmpeg_bin}",
                provider=self._PROVIDER,
            ) from err
        if completed.returncode != 0:
            raise RenderBackendError(
                f"FFmpeg failed with exit code {completed.returncode}: {completed.stderr}",
                provider=self._PROVIDER,
            )
        return completed

    @staticmethod
    def _escape_concat_path(chunk_path: Path) -> str:
        return chunk_path.resolve().as_posix().replace("'", "'\\''")
