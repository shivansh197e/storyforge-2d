"""End-to-end application facade tests with real offline application services."""
from __future__ import annotations

from pathlib import Path

import pytest

from storyforge.domain.errors import StudioPluginError
from storyforge.domain.ir import EpisodeIR
from storyforge.domain.protocols import IRenderBackend, RenderChunkResult
from storyforge.presentation.factory import OfflineDemoLLMProvider, create_offline_facade


class FakeRenderBackend(IRenderBackend):
    def __init__(self) -> None:
        self.mux_calls = 0

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"offline-chunk")
        return RenderChunkResult(
            chunk_path=output_path,
            duration_ms=5000,
            frame_count=60,
            metadata={"scene_id": str(scene_ir["scene_id"])},
        )

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        self.mux_calls += 1
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"offline-master")
        return output_path


def test_facade_full_offline_lifecycle_and_status(tmp_path: Path) -> None:
    renderer = FakeRenderBackend()
    facade, store = create_offline_facade(
        tmp_path / "studio",
        width=320,
        height=180,
        fps=12,
        renderer_override=renderer,
    )
    try:
        draft = facade.draft_story(
            episode_id="ep01",
            raw_story="  A generic hero follows a trail home.  ",
            target_minutes=5,
        )
        compiled = facade.approve_and_compile(
            episode_id="ep01",
            approver="reviewer",
            edited_script=draft.formatted_script,
        )
        output_path = tmp_path / "output" / "episode.mp4"
        rendered = facade.render_episode(
            episode_id="ep01",
            output_video_path=output_path,
        )
        status = facade.get_status("ep01")
        persisted = store.load("ep01")
    finally:
        store.close()

    assert draft.state_name == "DRAFT"
    assert "A generic hero follows a trail home." in draft.formatted_script
    assert compiled.state_name == "APPROVED"
    assert compiled.validation.is_valid
    assert compiled.episode_ir.acts[0].scenes[0].shots[0].duration_sec == 5.0
    assert rendered.state_name == "MASTERED"
    assert rendered.output_video_path == output_path
    assert output_path.read_bytes() == b"offline-master"
    assert renderer.mux_calls == 1
    assert status == {
        "episode_id": "ep01",
        "state": "MASTERED",
        "history": ["DRAFT", "APPROVED", "VOICED", "RENDERED", "MASTERED"],
        "approved_by": "reviewer",
        "failure_reason": None,
        "has_ir": True,
    }
    assert persisted is not None
    assert persisted.state.name == "MASTERED"


def test_missing_episode_raises_studio_plugin_error(tmp_path: Path) -> None:
    facade, store = create_offline_facade(
        tmp_path / "studio",
        width=320,
        height=180,
        renderer_override=FakeRenderBackend(),
    )
    try:
        with pytest.raises(StudioPluginError, match="Episode checkpoint not found") as exc_info:
            facade.get_status("missing")
    finally:
        store.close()
    assert exc_info.value.provider == "studio_facade"
    assert exc_info.value.retryable is False


def test_offline_llm_provider_wraps_story_and_uses_fallback_dialogue() -> None:
    provider = OfflineDemoLLMProvider()
    formatted = provider.format_story_to_script("  A story  ", target_minutes=7)
    episode_ir = provider.compile_script_to_ir("", style_pack_id="notepaper-sketch")

    assert "SCENE 1" in formatted
    assert "A story" in formatted
    assert "7 minutes" in formatted
    parsed = EpisodeIR.model_validate(episode_ir)
    assert parsed.acts[0].scenes[0].shots[0].dialogue[0].text == "Hello from StoryForge 2D!"
