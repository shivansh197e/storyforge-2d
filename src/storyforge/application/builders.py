"""Builder Pattern - Fluent builders for EpisodeIR and FFmpeg filter graphs."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from storyforge.domain.ir import (
    ActIR,
    AudioMixConfig,
    EpisodeIR,
    SceneIR,
)


@dataclass(frozen=False, slots=True)
class EpisodeIRStepBuilder:
    """Fluent step builder for EpisodeIR with validation."""

    _episode_id: str | None = field(default=None, repr=False)
    _title: str | None = field(default=None, repr=False)
    _style_pack_id: str | None = field(default=None, repr=False)
    _fps: Literal[24, 30] = field(default=24, repr=False)
    _width: int = field(default=1920, repr=False)
    _height: int = field(default=1080, repr=False)
    _audio_mix: AudioMixConfig = field(default_factory=AudioMixConfig, repr=False)
    _acts: list[ActIR] = field(default_factory=list, repr=False)

    def with_meta(
        self,
        episode_id: str,
        title: str,
        style_pack_id: str,
        fps: Literal[24, 30] = 24,
        width: int = 1920,
        height: int = 1080,
    ) -> EpisodeIRStepBuilder:
        """Set episode metadata."""
        self._episode_id = episode_id
        self._title = title
        self._style_pack_id = style_pack_id
        self._fps = fps
        self._width = width
        self._height = height
        return self

    def with_audio_mix(self, audio_mix: AudioMixConfig) -> EpisodeIRStepBuilder:
        """Set audio mix configuration."""
        self._audio_mix = audio_mix
        return self

    def add_act(
        self,
        act_number: int,
        title: str,
        scenes: list[SceneIR],
    ) -> EpisodeIRStepBuilder:
        """Add an act with scenes."""
        act = ActIR(
            act_number=act_number,
            title=title,
            scenes=tuple(scenes),
        )
        self._acts.append(act)
        return self

    def build(self) -> EpisodeIR:
        """Build the EpisodeIR, validating required steps."""
        if not self._episode_id or not self._episode_id.strip():
            raise ValueError("episode_id is required (call with_meta first)")
        if not self._title or not self._title.strip():
            raise ValueError("title is required (call with_meta first)")
        if not self._style_pack_id or not self._style_pack_id.strip():
            raise ValueError("style_pack_id is required (call with_meta first)")
        if not self._acts:
            raise ValueError("at least one act is required (call add_act)")

        return EpisodeIR(
            episode_id=self._episode_id,
            title=self._title,
            style_pack_id=self._style_pack_id,
            fps=self._fps,
            width=self._width,
            height=self._height,
            audio_mix=self._audio_mix,
            acts=tuple(self._acts),
        )


@dataclass(frozen=False, slots=True)
class FFmpegFilterGraphBuilder:
    """Pure-Python builder for deterministic FFmpeg -filter_complex strings."""

    _steps: list[str] = field(default_factory=list, repr=False)
    _label_counter: int = field(default=0, repr=False)

    def _next_label(self) -> str:
        """Generate next unique label."""
        self._label_counter += 1
        return f"v{self._label_counter}"

    def add_ken_burns(
        self,
        input_label: str,
        output_label: str | None = None,
        width: int = 1920,
        height: int = 1080,
        fps: int = 24,
        duration_sec: float = 5.0,
        zoom_start: float = 1.0,
        zoom_end: float = 1.08,
    ) -> FFmpegFilterGraphBuilder:
        """Add Ken Burns zoom/pan effect."""
        out = output_label or self._next_label()
        total_frames = max(1, int(duration_sec * fps))
        zoom_expr = f"{zoom_start}+({zoom_end}-{zoom_start})*on/{total_frames}"
        filter_str = (
            f"[{input_label}]"
            f"zoompan=z='{zoom_expr}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={total_frames}:s={width}x{height}:fps={fps}"
            f"[{out}]"
        )
        self._steps.append(filter_str)
        return self

    def add_overlay(
        self,
        base_label: str,
        overlay_label: str,
        output_label: str | None = None,
        x: int | str = 0,
        y: int | str = 0,
    ) -> FFmpegFilterGraphBuilder:
        """Add overlay on top of base video."""
        out = output_label or self._next_label()
        filter_str = f"[{base_label}][{overlay_label}]overlay={x}:{y}[{out}]"
        self._steps.append(filter_str)
        return self

    def add_loudnorm(
        self,
        input_label: str,
        output_label: str | None = None,
        target_lufs: float = -14.0,
        true_peak: float = -1.0,
    ) -> FFmpegFilterGraphBuilder:
        """Add loudness normalization filter."""
        out = output_label or self._next_label()
        filter_str = (
            f"[{input_label}]"
            f"loudnorm=I={target_lufs}:TP={true_peak}:LRA=11:print_format=summary"
            f"[{out}]"
        )
        self._steps.append(filter_str)
        return self

    def build(self) -> str:
        """Build the complete filter_complex string."""
        if not self._steps:
            raise ValueError("filter graph is empty (add at least one filter step)")
        return ";".join(self._steps)