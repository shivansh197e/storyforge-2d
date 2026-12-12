from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from storyforge.domain.null_objects import (
    IBGMTrack,
    IOverlayLayer,
    ISFXTrack,
    NullBGMTrack,
    NullOverlayLayer,
    NullSFXTrack,
)

"""Tests for Null Object Pattern implementations."""


class TestNullSFXTrack:
    """Tests for NullSFXTrack."""

    def test_protocol_compliance(self) -> None:
        null_sfx = NullSFXTrack()
        assert isinstance(null_sfx, ISFXTrack)

    def test_default_attributes(self) -> None:
        null_sfx = NullSFXTrack()
        assert null_sfx.is_active is False
        assert null_sfx.gain_db == 0.0

    def test_render_commands_empty(self) -> None:
        null_sfx = NullSFXTrack()
        assert null_sfx.render_commands() == ()

    def test_custom_attributes(self) -> None:
        null_sfx = NullSFXTrack(is_active=True, gain_db=-6.0)
        assert null_sfx.is_active is True
        assert null_sfx.gain_db == -6.0


class TestNullBGMTrack:
    """Tests for NullBGMTrack."""

    def test_protocol_compliance(self) -> None:
        null_bgm = NullBGMTrack()
        assert isinstance(null_bgm, IBGMTrack)

    def test_default_attributes(self) -> None:
        null_bgm = NullBGMTrack()
        assert null_bgm.is_active is False
        assert null_bgm.gain_db == 0.0

    def test_render_commands_empty(self) -> None:
        null_bgm = NullBGMTrack()
        assert null_bgm.render_commands() == ()

    def test_custom_attributes(self) -> None:
        null_bgm = NullBGMTrack(is_active=True, gain_db=-12.0)
        assert null_bgm.is_active is True
        assert null_bgm.gain_db == -12.0


class TestNullOverlayLayer:
    """Tests for NullOverlayLayer."""

    def test_protocol_compliance(self) -> None:
        null_overlay = NullOverlayLayer()
        assert isinstance(null_overlay, IOverlayLayer)

    def test_default_attributes(self) -> None:
        null_overlay = NullOverlayLayer()
        assert null_overlay.is_active is False
        assert null_overlay.opacity == 0.0

    def test_render_commands_empty(self) -> None:
        null_overlay = NullOverlayLayer()
        assert null_overlay.render_commands() == ()

    def test_custom_attributes(self) -> None:
        null_overlay = NullOverlayLayer(is_active=True, opacity=0.5)
        assert null_overlay.is_active is True
        assert null_overlay.opacity == 0.5


class TestNullObjectsImmutability:
    """Tests for frozen dataclass immutability."""

    def test_null_sfx_immutable(self) -> None:
        null_sfx = NullSFXTrack()
        with pytest.raises(FrozenInstanceError):
            null_sfx.is_active = True

    def test_null_bgm_immutable(self) -> None:
        null_bgm = NullBGMTrack()
        with pytest.raises(FrozenInstanceError):
            null_bgm.gain_db = -6.0

    def test_null_overlay_immutable(self) -> None:
        null_overlay = NullOverlayLayer()
        with pytest.raises(FrozenInstanceError):
            null_overlay.opacity = 0.5