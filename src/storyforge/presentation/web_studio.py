"""Local FastAPI web studio using JSON APIs and a dependency-free HTML UI."""
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from pydantic import BaseModel

from storyforge.application.studio_facade import StudioEngineFacade
from storyforge.domain.errors import StudioPluginError
from storyforge.infrastructure.checkpoint_store import SQLiteCheckpointCaretaker
from storyforge.presentation.factory import create_offline_facade


class _DraftRequest(BaseModel):
    raw_story: str
    target_minutes: int = 15


class _ApproveRequest(BaseModel):
    approver: str = "creator"
    edited_script: str
    style_pack_id: str = "pebble-chibi"


_STUDIO_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>StoryForge 2D Studio</title>
  <style>
    body { max-width: 880px; margin: 2rem auto; padding: 0 1rem; font-family: sans-serif; }
    textarea { width: 100%; min-height: 130px; margin: 0.5rem 0 1rem; }
    input, button { padding: 0.5rem; margin: 0.25rem 0; }
    button { cursor: pointer; }
    video { width: 100%; margin-top: 1rem; }
    #status { white-space: pre-wrap; }
  </style>
</head>
<body>
  <h1>StoryForge 2D Studio</h1>
  <label>Episode ID <input id="episode-id" value="ep01"></label>
  <label for="raw-story">Raw story</label>
  <textarea id="raw-story">A generic hero follows a paper trail home.</textarea>
  <button onclick="run(draftStory)">Draft</button>
  <label for="script">HITL script (edit before approval)</label>
  <textarea id="script"></textarea>
  <button onclick="run(approveScript)">Approve &amp; Compile</button>
  <button onclick="run(renderEpisode)">Render MP4</button>
  <p id="status" role="status">Ready.</p>
  <video id="video" controls></video>
<script>
const byId = id => document.getElementById(id);
const episodeId = () => byId("episode-id").value;
const show = value => {
  byId("status").textContent = typeof value === "string" ? value : JSON.stringify(value, null, 2);
};
async function api(action, body) {
  const options = {method: "POST"};
  if (body !== undefined) {
    options.headers = {"Content-Type": "application/json"};
    options.body = JSON.stringify(body);
  }
  const url = `/api/episodes/${encodeURIComponent(episodeId())}/${action}`;
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail || response.statusText);
  return data;
}
async function run(action) {
  try { await action(); } catch (error) { show(error.message); }
}
async function draftStory() {
  const data = await api("draft", {raw_story: byId("raw-story").value, target_minutes: 15});
  byId("script").value = data.formatted_script;
  show(data);
}
async function approveScript() {
  show(await api("approve", {edited_script: byId("script").value, approver: "creator"}));
}
async function renderEpisode() {
  const data = await api("render");
  show(data);
  byId("video").src = `${data.video_url}?t=${Date.now()}`;
  byId("video").load();
}
</script>
</body>
</html>"""


def _validate_episode_id(episode_id: str) -> None:
    if not episode_id.strip() or any(token in episode_id for token in ("/", "\\", "..")):
        raise HTTPException(status_code=400, detail="Unsafe episode_id")


def create_studio_app(
    work_dir: Path = Path(".storyforge"),
    *,
    facade_factory: Callable[
        [Path], tuple[StudioEngineFacade, SQLiteCheckpointCaretaker | ExitStack]
    ] = create_offline_facade,
) -> FastAPI:
    """Create a local-only web UI backed by a fresh facade per request."""
    app = FastAPI(title="StoryForge 2D Studio")

    def facade_dependency() -> Iterator[StudioEngineFacade]:
        facade, closer = facade_factory(work_dir)
        try:
            yield facade
        finally:
            closer.close()

    @app.exception_handler(StudioPluginError)
    async def handle_plugin_error(_request: Request, error: StudioPluginError) -> JSONResponse:
        message = str(error)
        status_code = 404 if "not found" in message.lower() else 400
        return JSONResponse(status_code=status_code, content={"detail": message})

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return _STUDIO_HTML

    @app.post("/api/episodes/{episode_id}/draft")
    def draft_episode(
        episode_id: str,
        payload: _DraftRequest,
        facade: Annotated[StudioEngineFacade, Depends(facade_dependency)],
    ) -> dict[str, object]:
        _validate_episode_id(episode_id)
        result = facade.draft_story(
            episode_id=episode_id,
            raw_story=payload.raw_story,
            target_minutes=payload.target_minutes,
        )
        return {
            "episode_id": result.episode_id,
            "formatted_script": result.formatted_script,
            "state_name": result.state_name,
        }

    @app.post("/api/episodes/{episode_id}/approve")
    def approve_episode(
        episode_id: str,
        payload: _ApproveRequest,
        facade: Annotated[StudioEngineFacade, Depends(facade_dependency)],
    ) -> dict[str, object]:
        _validate_episode_id(episode_id)
        result = facade.approve_and_compile(
            episode_id=episode_id,
            approver=payload.approver,
            edited_script=payload.edited_script,
            style_pack_id=payload.style_pack_id,
        )
        shot_count = sum(
            len(scene.shots)
            for act in result.episode_ir.acts
            for scene in act.scenes
        )
        return {
            "episode_id": result.episode_id,
            "state_name": result.state_name,
            "shot_count": shot_count,
        }

    @app.post("/api/episodes/{episode_id}/render")
    def render_episode(
        episode_id: str,
        facade: Annotated[StudioEngineFacade, Depends(facade_dependency)],
    ) -> dict[str, object]:
        _validate_episode_id(episode_id)
        result = facade.render_episode(
            episode_id=episode_id,
            output_video_path=work_dir / episode_id / "episode.mp4",
        )
        return {
            "episode_id": result.episode_id,
            "state_name": result.state_name,
            "video_url": f"/api/episodes/{episode_id}/video",
            "total_visemes": result.total_visemes,
        }

    @app.get("/api/episodes/{episode_id}/status")
    def episode_status(
        episode_id: str,
        facade: Annotated[StudioEngineFacade, Depends(facade_dependency)],
    ) -> dict[str, object]:
        _validate_episode_id(episode_id)
        return facade.get_status(episode_id)

    @app.get("/api/episodes/{episode_id}/video")
    def episode_video(episode_id: str) -> FileResponse:
        _validate_episode_id(episode_id)
        video_path = work_dir / episode_id / "episode.mp4"
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail="Video not found")
        return FileResponse(video_path, media_type="video/mp4")

    return app
