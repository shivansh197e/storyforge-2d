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
    monkeypatch.setenv("STORYFORGE_TTS_PROVIDER", "gemini")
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


def test_web_studio_static_assets_and_info_modes(tmp_path: Path) -> None:
    def offline_factory(work_dir: Path):
        return create_offline_facade(
            work_dir,
            width=320,
            height=180,
            fps=12,
            renderer_override=FakeRenderBackend(),
        )

    default_client = TestClient(
        create_studio_app(tmp_path / "studio_default", facade_factory=offline_factory)
    )
    index = default_client.get("/")
    assert "/static/studio.css?v=1.2.1" in index.text
    assert "/static/studio.js?v=1.2.1" in index.text
    assert default_client.get("/static/studio.css").status_code == 200
    assert default_client.get("/static/studio.js").status_code == 200
    default_info = default_client.get("/api/studio/info").json()
    assert default_info["status"] == "ok"
    assert default_info["mode"] == "OFFLINE"
    assert default_info["version"] == "1.2.1"
    assert default_info["render_backend"] in ("anicraft", "ffmpeg")

    live_client = TestClient(
        create_studio_app(
            tmp_path / "studio_live",
            facade_factory=offline_factory,
            mode="LIVE",
        )
    )
    live_info = live_client.get("/api/studio/info").json()
    assert live_info["status"] == "ok"
    assert live_info["mode"] == "LIVE"
    assert live_info["version"] == "1.2.1"
    assert live_info["render_backend"] in ("anicraft", "ffmpeg")


def test_web_studio_episodes_list_and_storyboard(tmp_path: Path) -> None:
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
    assert client.get("/api/episodes").json() == {"episodes": []}
    assert client.get("/api/episodes/missing/storyboard").status_code == 404

    drafted = client.post(
        "/api/episodes/ep-sb/draft",
        json={"raw_story": "A lantern lights a quiet dock."},
    )
    assert drafted.status_code == 200

    draft_sb = client.get("/api/episodes/ep-sb/storyboard")
    assert draft_sb.status_code == 200
    assert draft_sb.json() == {
        "episode_id": "ep-sb",
        "state": "DRAFT",
        "has_ir": False,
        "title": "",
        "style_pack_id": "",
        "fps": 24,
        "width": 1920,
        "height": 1080,
        "total_duration_sec": 0.0,
        "shot_count": 0,
        "acts": [],
    }

    episodes_after_draft = client.get("/api/episodes").json()["episodes"]
    assert len(episodes_after_draft) == 1
    assert episodes_after_draft[0]["episode_id"] == "ep-sb"
    assert episodes_after_draft[0]["state"] == "DRAFT"
    assert episodes_after_draft[0]["has_ir"] is False
    assert episodes_after_draft[0]["has_video"] is False

    approved = client.post(
        "/api/episodes/ep-sb/approve",
        json={"edited_script": drafted.json()["formatted_script"]},
    )
    assert approved.status_code == 200

    approved_sb = client.get("/api/episodes/ep-sb/storyboard")
    assert approved_sb.status_code == 200
    body = approved_sb.json()
    assert body["state"] == "APPROVED"
    assert body["has_ir"] is True
    assert body["shot_count"] == 1
    assert body["total_duration_sec"] == 5.0
    shot = body["acts"][0]["scenes"][0]["shots"][0]
    assert shot["shot_id"] == "demo_shot"
    assert shot["camera"] == {"zoom_start": 1.0, "zoom_end": 1.08}
    assert shot["dialogue"][0]["speaker_id"] == "narrator"

    assert client.post("/api/episodes/ep-sb/render").status_code == 200
    episodes_after_render = client.get("/api/episodes").json()["episodes"]
    assert episodes_after_render[0]["has_ir"] is True
    assert episodes_after_render[0]["has_video"] is True


def test_web_studio_style_packs_discovery_and_private_override(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    public_dir = tmp_path / "public"
    private_dir = tmp_path / "private"
    (public_dir / "pebble-chibi").mkdir(parents=True)
    (public_dir / "pebble-chibi" / "pack.json").write_text("{}", encoding="utf-8")
    (public_dir / "editorial-pop").mkdir(parents=True)
    (private_dir / "pebble-chibi").mkdir(parents=True)
    (private_dir / "custom-studio").mkdir(parents=True)
    monkeypatch.setenv("STORYFORGE_STYLE_PATHS", str(private_dir))

    def offline_factory(work_dir: Path):
        return create_offline_facade(
            work_dir,
            width=320,
            height=180,
            fps=12,
            renderer_override=FakeRenderBackend(),
        )

    client = TestClient(
        create_studio_app(
            tmp_path / "studio",
            facade_factory=offline_factory,
            public_packs_dir=public_dir,
        )
    )
    resp = client.get("/api/style-packs")
    assert resp.status_code == 200
    assert resp.json() == {
        "packs": [
            {
                "id": "custom-studio",
                "name": "Custom Studio",
                "source": "private",
                "has_manifest": False,
            },
            {
                "id": "editorial-pop",
                "name": "Editorial Pop",
                "source": "public",
                "has_manifest": False,
            },
            {
                "id": "pebble-chibi",
                "name": "Pebble Chibi",
                "source": "private",
                "has_manifest": False,
            },
        ]
    }


def test_web_studio_episode_id_and_target_minutes_validation(tmp_path: Path) -> None:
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

    assert client.get("/api/episodes/..%5Csecret/storyboard").status_code == 400
    assert (
        client.post("/api/episodes/%20ep01%20/draft", json={"raw_story": "hi"}).status_code == 400
    )
    assert (
        client.post("/api/episodes/%20ep01%20/approve", json={"edited_script": "hi"}).status_code
        == 400
    )
    assert client.post("/api/episodes/%20ep01%20/render").status_code == 400
    assert client.get("/api/episodes/%20ep01%20/status").status_code == 400
    assert client.get("/api/episodes/%20ep01%20/storyboard").status_code == 400

    for bad_minutes in (0, -5, 61):
        resp = client.post(
            "/api/episodes/ep-bounds/draft",
            json={"raw_story": "hi", "target_minutes": bad_minutes},
        )
        assert resp.status_code == 422

    drafted = client.post("/api/episodes/ep%231/draft", json={"raw_story": "hash id"})
    assert drafted.status_code == 200
    approved = client.post(
        "/api/episodes/ep%231/approve",
        json={"edited_script": drafted.json()["formatted_script"]},
    )
    assert approved.status_code == 200
    rendered = client.post("/api/episodes/ep%231/render")
    assert rendered.status_code == 200
    video_url = rendered.json()["video_url"]
    assert video_url == "/api/episodes/ep%231/video"
    assert client.get(video_url).status_code == 200


def test_facade_list_episodes_fallback_and_cli_studio_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    from storyforge.presentation import cli, web_studio

    class _NonListingStore:
        def save(self, context: object) -> object:
            return context

        def load(self, episode_id: str) -> None:
            return None

    facade, closer = create_offline_facade(
        tmp_path / "fallback",
        width=320,
        height=180,
        fps=12,
        renderer_override=FakeRenderBackend(),
    )
    try:
        facade._checkpoint_store = _NonListingStore()  # type: ignore[assignment]
        assert facade.list_episodes() == []
    finally:
        closer.close()

    captured_modes: list[str] = []

    def fake_create_studio_app(
        work_dir: Path = Path(".storyforge"),
        *,
        facade_factory: object = None,
        mode: str = "OFFLINE",
        public_packs_dir: Path | None = None,
    ) -> object:
        captured_modes.append(mode)
        return object()

    fake_uvicorn = types.SimpleNamespace(run=lambda _app, host, port: None)
    monkeypatch.setattr(web_studio, "create_studio_app", fake_create_studio_app)
    monkeypatch.setitem(__import__("sys").modules, "uvicorn", fake_uvicorn)

    cli.studio(work_dir=tmp_path / "cli_off", live=False)
    cli.studio(work_dir=tmp_path / "cli_live", live=True)
    assert captured_modes == ["OFFLINE", "LIVE"]


def test_discover_pack_cards_symlinked_public_pack(tmp_path: Path) -> None:
    from storyforge.presentation.web_studio import _discover_pack_cards

    public_dir = tmp_path / "public"
    target_dir = tmp_path / "shared_pack"
    public_dir.mkdir()
    target_dir.mkdir()
    (target_dir / "pack.json").write_text("{}", encoding="utf-8")
    link_path = public_dir / "linked-pack"
    try:
        link_path.symlink_to(target_dir, target_is_directory=True)
    except OSError:
        pytest.skip("OS does not permit directory symlinks without elevation")

    cards = _discover_pack_cards(public_dir)
    assert cards == [
        {
            "id": "linked-pack",
            "name": "Linked Pack",
            "source": "public",
            "has_manifest": True,
        }
    ]


def test_web_studio_anicraft_project_endpoint(tmp_path: Path) -> None:
    def offline_factory(work_dir: Path):
        return create_offline_facade(
            work_dir,
            width=320,
            height=180,
            fps=12,
            renderer_override=FakeRenderBackend(),
        )

    work_dir = tmp_path / "studio"
    client = TestClient(create_studio_app(work_dir, facade_factory=offline_factory))

    assert client.get("/api/episodes/..%5Csecret/anicraft").status_code == 400
    assert client.get("/api/episodes/ep-ani/anicraft").status_code == 404

    project_path = work_dir / "ep-ani" / "episode.anicraft"
    project_path.parent.mkdir(parents=True, exist_ok=True)
    project_path.write_text('{"format":"anicraft"}', encoding="utf-8")

    resp = client.get("/api/episodes/ep-ani/anicraft")
    assert resp.status_code == 200
    assert resp.text == '{"format":"anicraft"}'
    assert "ep-ani.anicraft" in resp.headers.get("content-disposition", "")
