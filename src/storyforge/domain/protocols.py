"""Domain protocols - zero infrastructure imports."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class VisemeCue:
    """Single viseme timing cue."""
    phoneme: str
    start_ms: int
    end_ms: int
    mouth_shape: str


@dataclass(frozen=True, slots=True)
class SynthesizedAudio:
    """Result of TTS synthesis."""
    audio_path: Path
    duration_ms: int
    sample_rate: int
    visemes: tuple[VisemeCue, ...]


@dataclass(frozen=True, slots=True)
class VoiceProfile:
    """Cloned voice profile metadata."""
    profile_name: str
    sample_paths: tuple[Path, ...]
    pitch_semitones: float
    eq_profile: dict[str, float]


@dataclass(frozen=True, slots=True)
class CharacterRigManifest:
    """Character rig pose sheet manifest."""
    character_id: str
    pose_paths: dict[str, Path]
    metadata: dict[str, object]


@dataclass(frozen=True, slots=True)
class RenderChunkResult:
    """Result of rendering a scene chunk."""
    chunk_path: Path
    duration_ms: int
    frame_count: int
    metadata: dict[str, object]


@runtime_checkable
class ILLMProvider(Protocol):
    """LLM provider for story formatting and IR compilation."""

    def format_story_to_script(
        self,
        raw_story: str,
        *,
        target_minutes: int = 15,
    ) -> str: ...

    def compile_script_to_ir(
        self,
        approved_script: str,
        *,
        style_pack_id: str,
    ) -> dict[str, object]: ...


@runtime_checkable
class IImageGenStrategy(Protocol):
    """Image generation strategy for poses and backgrounds."""

    def generate_pose_sheet(
        self,
        prompt: str,
        *,
        poses: tuple[str, ...],
        output_dir: Path,
    ) -> CharacterRigManifest: ...

    def generate_background(
        self,
        prompt: str,
        *,
        width: int = 2400,
        height: int = 1350,
        output_path: Path,
    ) -> Path: ...


@runtime_checkable
class ITTSProvider(Protocol):
    """Text-to-speech provider."""

    def synthesize_dialogue(
        self,
        text: str,
        *,
        voice_id: str,
        output_path: Path,
        emotion: str = "neutral",
    ) -> SynthesizedAudio: ...


@runtime_checkable
class IVoiceCloner(Protocol):
    """Voice cloning provider (segregated from ITTSProvider per ISP/LSP)."""

    def clone_voice_profile(
        self,
        sample_paths: tuple[Path, ...],
        *,
        profile_name: str,
    ) -> VoiceProfile: ...

    def tweak_voice_pitch_eq(
        self,
        input_audio: Path,
        *,
        semitones: float,
        output_path: Path,
    ) -> Path: ...


@runtime_checkable
class ILipSyncEngine(Protocol):
    """Lip-sync engine for viseme extraction."""

    def extract_visemes(
        self,
        audio_path: Path,
        *,
        language: str = "hi-en",
    ) -> tuple[VisemeCue, ...]: ...


@runtime_checkable
class IRenderBackend(Protocol):
    """Video render backend."""

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult: ...

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path: ...