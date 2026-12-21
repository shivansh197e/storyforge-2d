"""Tests for live facade composition-root wiring."""
from __future__ import annotations

from pathlib import Path

import pytest

from storyforge.domain.protocols import IRenderBackend, RenderChunkResult
from storyforge.infrastructure.image_adapters import NanoBananaImageAdapter
from storyforge.presentation import factory
from storyforge.presentation.factory import create_live_facade


class _NoopRenderer(IRenderBackend):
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
        raise NotImplementedError


def test_create_live_facade_wires_and_closes_nano_banana_image_adapter(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("STORYFORGE_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("STORYFORGE_IMAGE_MODEL", "test-image-model")
    monkeypatch.setattr(factory.shutil, "which", lambda _name: None)

    assets_dir = tmp_path / "custom_assets"
    facade, closer = create_live_facade(
        tmp_path / "live",
        assets_dir=assets_dir,
        renderer_override=_NoopRenderer(),
    )
    image_gen = facade._render_orchestrator._image_gen
    try:
        assert isinstance(image_gen, NanoBananaImageAdapter)
        assert image_gen._model == "test-image-model"
        assert facade._render_orchestrator._assets_dir == assets_dir
    finally:
        closer.close()
    assert image_gen._client is None
