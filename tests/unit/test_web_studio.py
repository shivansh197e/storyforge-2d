"""Tests for the local FastAPI studio and environment-selected live wiring."""
from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from storyforge.domain.protocols import IRenderBackend, RenderChunkResult
from storyforge.infrastructure.ai_proxy import CachingRetryLLMProxy
from storyforge.infrastructure.lipsync_adapters import HeuristicLipSyncAdapter
from storyforge.infrastructure.llm_adapters import NemotronLLMAdapter
from storyforge.infrastructure.voice_adapters import GeminiTTSAdapter
from storyforge.presentation import factory
from storyforge.presentation.factory import create_live_facade, create_offline_facade
from storyforge.presentation.web_studio import create_studio_app


class FakeRenderBackend(IRenderBackend):
    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"web-chunk")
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
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"web-studio-mp4")
        return output_path


def test_web_studio_full_workflow_and_error_mapping(tmp_path: Path) -> None:
    def offline_factory(work_dir: Path):
        return create_offline_facade(
            work_dir,
            width=320,
            height=180,
            fps=12,
            renderer_override=FakeRenderBackend(),
        )

    client = TestClient(
        create_studio_app(tmp_path / "studio", facade_factory=offline_factory)
    )

    index = client.get("/")
    assert index.status_code == 200
    assert "StoryForge 2D Studio" in index.text
    assert "fetch(" in index.text
    assert "<video" in index.text
    assert 'onclick="run(draftStory)"' in index.text
    assert 'onclick="run(approveScript)"' in index.text
    assert 'onclick="run(renderEpisode)"' in index.text
    assert "?t=${Date.now()}" in index.text

    drafted = client.post(
        "/api/episodes/ep-web/draft",
        json={"raw_story": "A generic hero finds a paper trail."},
    )
    assert drafted.status_code == 200, drafted.text
    assert drafted.json()["state_name"] == "DRAFT"

    approved = client.post(
        "/api/episodes/ep-web/approve",
        json={"edited_script": drafted.json()["formatted_script"]},
    )
    assert approved.status_code == 200, approved.text
    assert approved.json() == {
        "episode_id": "ep-web",
        "state_name": "APPROVED",
        "shot_count": 1,
    }

    status = client.get("/api/episodes/ep-web/status")
    assert status.status_code == 200
    assert status.json()["state"] == "APPROVED"
    assert status.json()["has_ir"] is True

    rendered = client.post("/api/episodes/ep-web/render")
    assert rendered.status_code == 200, rendered.text
    assert rendered.json()["state_name"] == "MASTERED"
    assert rendered.json()["video_url"] == "/api/episodes/ep-web/video"
    assert rendered.json()["total_visemes"] > 0

    video = client.get("/api/episodes/ep-web/video")
    assert video.status_code == 200
    assert video.content == b"web-studio-mp4"
    assert video.headers["content-type"] == "video/mp4"

    missing_episode = client.get("/api/episodes/unknown/status")
    assert missing_episode.status_code == 404
    missing_video = client.get("/api/episodes/unknown/video")
    assert missing_video.status_code == 404
    traversal = client.get("/api/episodes/..%5Csecret/status")
    assert traversal.status_code == 400


def test_live_facade_loads_dotenv_preserves_shell_and_closes_http_clients(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    Path(".env").write_text(
        "# test configuration\n"
        "STORYFORGE_LLM_PROVIDER=gemini\n"
        "STORYFORGE_LLM_MODEL=test-nemotron-model\n"
        "STORYFORGE_TTS_MODEL=test-tts-model\n"
        "NVIDIA_API_KEY=test-nvidia-key\n"
        "GEMINI_API_KEY=test-gemini-key\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("STORYFORGE_LLM_PROVIDER", "nemotron")
    for name in (
        "STORYFORGE_LLM_MODEL",
        "STORYFORGE_TTS_MODEL",
        "NVIDIA_API_KEY",
        "GEMINI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(factory.shutil, "which", lambda _name: None)

    facade, closer = create_live_facade(
        tmp_path / "live",
        renderer_override=FakeRenderBackend(),
    )
    llm_proxy = facade._story_pipeline._llm
    llm = llm_proxy._inner
    tts = facade._render_orchestrator._tts
    try:
        assert isinstance(llm_proxy, CachingRetryLLMProxy)
        assert isinstance(llm, NemotronLLMAdapter)
        assert llm._model == "test-nemotron-model"
        assert isinstance(tts, GeminiTTSAdapter)
        assert "/models/test-tts-model:generateContent" in tts._base_url
        assert isinstance(facade._render_orchestrator._lipsync, HeuristicLipSyncAdapter)
    finally:
        closer.close()
    assert llm._client is None
    assert tts._client is None
