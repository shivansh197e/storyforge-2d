"""Local FastAPI web studio using JSON APIs and static vanilla HTML/CSS/JS."""
from collections.abc import Callable, Iterator
from contextlib import ExitStack
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from storyforge.application.studio_facade import StudioEngineFacade
from storyforge.domain.errors import StudioPluginError
from storyforge.infrastructure.anicraft_renderer import detect_anicraft_cli
from storyforge.infrastructure.checkpoint_store import SQLiteCheckpointCaretaker
from storyforge.infrastructure.plugin_registry import PluginRegistry
from storyforge.presentation.factory import create_offline_facade

STATIC_DIR = Path(__file__).resolve().parent / "static"
STUDIO_VERSION = "1.2.1"


class _DraftRequest(BaseModel):
    raw_story: str
    target_minutes: int = Field(default=15, ge=1, le=60)


class _ApproveRequest(BaseModel):
    approver: str = "creator"
    edited_script: str
    style_pack_id: str = "pebble-chibi"


def _validate_episode_id(episode_id: str) -> None:
    if (
        not episode_id
        or episode_id != episode_id.strip()
        or any(token in episode_id for token in ("/", "\\", ".."))
    ):
        raise HTTPException(status_code=400, detail="Unsafe episode_id")


def _discover_pack_cards(public_packs_dir: Path | None) -> list[dict[str, object]]:
    resolved_packs_dir = public_packs_dir or (Path.cwd() / "packs" / "public")
    discovered = PluginRegistry().discover_style_packs(public_dir=resolved_packs_dir)
    resolved_public = resolved_packs_dir.resolve()
    cards: list[dict[str, object]] = []
    for pack_id in sorted(discovered):
        pack_path = discovered[pack_id]
        source = "public" if pack_path.parent.resolve() == resolved_public else "private"
        title_name = pack_id.replace("-", " ").replace("_", " ").title()
        cards.append(
            {
                "id": pack_id,
                "name": title_name,
                "source": source,
                "has_manifest": (pack_path / "pack.json").is_file(),
            }
        )
    return cards


def _register_core_routes(
    app: FastAPI,
    *,
    mode: str,
    public_packs_dir: Path | None,
) -> None:
    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))

    @app.get("/api/studio/info")
    def studio_info() -> dict[str, str]:
        backend = "anicraft" if detect_anicraft_cli() is not None else "ffmpeg"
        return {
            "status": "ok",
            "mode": mode,
            "version": STUDIO_VERSION,
            "render_backend": backend,
        }

    @app.get("/api/style-packs")
    def style_packs() -> dict[str, list[dict[str, object]]]:
        return {"packs": _discover_pack_cards(public_packs_dir)}


def _register_episode_routes(
    app: FastAPI,
    *,
    work_dir: Path,
    facade_dependency: Callable[[], Iterator[StudioEngineFacade]],
) -> None:
    @app.get("/api/episodes")
    def list_episodes(
        facade: Annotated[StudioEngineFacade, Depends(facade_dependency)],
    ) -> dict[str, list[dict[str, object]]]:
        episodes = [
            {
                **item,
                "has_video": (work_dir / str(item["episode_id"]) / "episode.mp4").is_file(),
            }
            for item in facade.list_episodes()
        ]
        return {"episodes": episodes}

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
            "video_url": f"/api/episodes/{quote(episode_id, safe='')}/video",
            "total_visemes": result.total_visemes,
        }

    @app.get("/api/episodes/{episode_id}/status")
    def episode_status(
        episode_id: str,
        facade: Annotated[StudioEngineFacade, Depends(facade_dependency)],
    ) -> dict[str, object]:
        _validate_episode_id(episode_id)
        return facade.get_status(episode_id)

    @app.get("/api/episodes/{episode_id}/storyboard")
    def episode_storyboard(
        episode_id: str,
        facade: Annotated[StudioEngineFacade, Depends(facade_dependency)],
    ) -> dict[str, object]:
        _validate_episode_id(episode_id)
        return facade.get_storyboard(episode_id)


def _register_artifact_routes(app: FastAPI, *, work_dir: Path) -> None:
    @app.get("/api/episodes/{episode_id}/video")
    def episode_video(episode_id: str) -> FileResponse:
        _validate_episode_id(episode_id)
        video_path = work_dir / episode_id / "episode.mp4"
        if not video_path.is_file():
            raise HTTPException(status_code=404, detail="Video not found")
        return FileResponse(video_path, media_type="video/mp4")

    @app.get("/api/episodes/{episode_id}/anicraft")
    def episode_anicraft(episode_id: str) -> FileResponse:
        _validate_episode_id(episode_id)
        project_path = work_dir / episode_id / "episode.anicraft"
        if not project_path.is_file():
            raise HTTPException(status_code=404, detail="AniCraft project not found")
        return FileResponse(
            project_path,
            media_type="application/json",
            filename=f"{episode_id}.anicraft",
        )


def create_studio_app(
    work_dir: Path = Path(".storyforge"),
    *,
    facade_factory: Callable[
        [Path], tuple[StudioEngineFacade, SQLiteCheckpointCaretaker | ExitStack]
    ] = create_offline_facade,
    mode: str = "OFFLINE",
    public_packs_dir: Path | None = None,
) -> FastAPI:
    """Create a local-only web UI backed by a fresh facade per request."""
    app = FastAPI(title="StoryForge 2D Studio")
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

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

    _register_core_routes(app, mode=mode, public_packs_dir=public_packs_dir)
    _register_episode_routes(app, work_dir=work_dir, facade_dependency=facade_dependency)
    _register_artifact_routes(app, work_dir=work_dir)
    return app
