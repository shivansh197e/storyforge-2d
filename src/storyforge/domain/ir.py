"""Domain IR models - frozen Pydantic v2 with strict validation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

VisemeCode = Literal["A", "B", "C", "D", "E", "F", "G", "H", "X"]


class AudioMixConfig(BaseModel):
    """Audio mixing configuration with loudness standards."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    target_lufs: float = Field(default=-14.0, ge=-18.0, le=-12.0)
    true_peak_dbtp: float = Field(default=-1.0, le=-1.0)
    bgm_duck_db: float = Field(default=-24.0, ge=-35.0, le=-15.0)


class CameraMotionIR(BaseModel):
    """Camera motion parameters for a shot."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    pan_x: float = 0.0
    pan_y: float = 0.0
    zoom_start: float = Field(default=1.0, ge=0.5, le=3.0)
    zoom_end: float = Field(default=1.0, ge=0.5, le=3.0)


class OverlayIR(BaseModel):
    """Overlay effect for a shot."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    overlay_type: Literal["whatsapp_bubble", "thought_cloud", "flashback", "rain", "sunset", "none"]
    text: str | None = None
    opacity: float = Field(default=1.0, ge=0.0, le=1.0)


class DialogueLineIR(BaseModel):
    """Single dialogue line within a shot."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    speaker_id: str
    text: str = Field(min_length=1)
    emotion: str = "neutral"
    pose_id: str
    expression_id: str = "neutral"
    viseme_override: VisemeCode | None = None


class ShotIR(BaseModel):
    """A single shot within a scene."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    shot_id: str
    duration_sec: float = Field(ge=0.5, le=45.0)
    background_id: str
    dialogue: tuple[DialogueLineIR, ...] = ()
    camera: CameraMotionIR = Field(default_factory=CameraMotionIR)
    overlays: tuple[OverlayIR, ...] = ()
    sfx_id: str | None = None


class SceneIR(BaseModel):
    """A scene containing multiple shots."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    scene_id: str
    shots: tuple[ShotIR, ...] = Field(min_length=1)
    bgm_id: str | None = None


class ActIR(BaseModel):
    """An act containing multiple scenes."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    act_number: int = Field(ge=1, le=4)
    title: str
    scenes: tuple[SceneIR, ...] = Field(min_length=1)


class EpisodeIR(BaseModel):
    """Complete episode IR with all acts and metadata."""
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    episode_id: str
    title: str
    style_pack_id: str
    fps: Literal[24, 30] = 24
    width: int = 1920
    height: int = 1080
    audio_mix: AudioMixConfig = Field(default_factory=AudioMixConfig)
    acts: tuple[ActIR, ...] = Field(min_length=1)

    @classmethod
    def export_json_schema(cls, output_path: Path) -> Path:
        """Write EpisodeIR JSON schema to output_path."""
        import json
        schema = cls.model_json_schema()
        output_path.write_text(json.dumps(schema, indent=2), encoding="utf-8")
        return output_path