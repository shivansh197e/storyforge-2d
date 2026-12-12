"""Null Object Pattern - safe no-op implementations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@runtime_checkable
class ISFXTrack(Protocol):
    """Protocol for SFX track."""
    is_active: bool
    gain_db: float

    def render_commands(self) -> tuple[str, ...]:
        ...


@runtime_checkable
class IBGMTrack(Protocol):
    """Protocol for BGM track."""
    is_active: bool
    gain_db: float

    def render_commands(self) -> tuple[str, ...]:
        ...


@runtime_checkable
class IOverlayLayer(Protocol):
    """Protocol for overlay layer."""
    is_active: bool
    opacity: float

    def render_commands(self) -> tuple[str, ...]:
        ...


@dataclass(frozen=True, slots=True)
class NullSFXTrack:
    """Null SFX track - no audio output."""
    is_active: bool = False
    gain_db: float = 0.0

    def render_commands(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class NullBGMTrack:
    """Null BGM track - no background music."""
    is_active: bool = False
    gain_db: float = 0.0

    def render_commands(self) -> tuple[str, ...]:
        return ()


@dataclass(frozen=True, slots=True)
class NullOverlayLayer:
    """Null overlay layer - no visual overlay."""
    is_active: bool = False
    opacity: float = 0.0

    def render_commands(self) -> tuple[str, ...]:
        return ()