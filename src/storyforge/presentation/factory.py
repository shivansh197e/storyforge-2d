"""Composition root for fully offline StoryForge demos and CLI workflows."""
from __future__ import annotations

import os
import shutil
from contextlib import ExitStack
from pathlib import Path

from storyforge.application.render_orchestrator import ParallelRenderOrchestrator
from storyforge.application.story_pipeline import StoryPipeline
from storyforge.application.studio_facade import StudioEngineFacade
from storyforge.domain.errors import StudioPluginError
from storyforge.domain.protocols import (
    IImageGenStrategy,
    ILipSyncEngine,
    ILLMProvider,
    IRenderBackend,
    ITTSProvider,
)
from storyforge.infrastructure.ai_proxy import CachingRetryLLMProxy
from storyforge.infrastructure.anicraft_renderer import (
    AniCraftRenderBackend,
    detect_anicraft_cli,
)
from storyforge.infrastructure.checkpoint_store import SQLiteCheckpointCaretaker
from storyforge.infrastructure.ffmpeg_renderer import PythonFFmpegRenderer
from storyforge.infrastructure.frame_pipe import detect_best_video_codec
from storyforge.infrastructure.image_adapters import (
    GeminiSvgBackgroundAdapter,
    NanoBananaImageAdapter,
    ProceduralImageAdapter,
)
from storyforge.infrastructure.lipsync_adapters import (
    HeuristicLipSyncAdapter,
    RhubarbLipSyncAdapter,
)
from storyforge.infrastructure.llm_adapters import GeminiLLMAdapter, NemotronLLMAdapter
from storyforge.infrastructure.render_cache import ContentAddressedRenderProxy
from storyforge.infrastructure.voice_adapters import (
    EdgeTTSAdapter,
    GeminiTTSAdapter,
    SilentWavTTSAdapter,
)


def _load_dotenv(env_path: Path = Path(".env")) -> None:
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip():
            os.environ.setdefault(key.strip(), value.strip())


class OfflineDemoLLMProvider(ILLMProvider):
    """Deterministic zero-API provider for demos and offline execution."""

    def format_story_to_script(
        self,
        raw_story: str,
        *,
        target_minutes: int = 15,
    ) -> str:
        """Wrap a story in a simple scene-script heading."""
        return (
            "SCENE 1 — OFFLINE STORY\n\n"
            f"{raw_story.strip()}\n\n"
            f"Target runtime: {target_minutes} minutes\n"
        )

    def compile_script_to_ir(
        self,
        approved_script: str,
        *,
        style_pack_id: str,
    ) -> dict[str, object]:
        """Compile a script into one valid five-second offline scene."""
        dialogue_text = approved_script[:200] or "Hello from StoryForge 2D!"
        return {
            "schema_version": "1.0",
            "episode_id": "offline_episode",
            "title": "Offline StoryForge Episode",
            "style_pack_id": style_pack_id,
            "acts": [
                {
                    "act_number": 1,
                    "title": "Act One",
                    "scenes": [
                        {
                            "scene_id": "demo_scene",
                            "shots": [
                                {
                                    "shot_id": "demo_shot",
                                    "duration_sec": 5.0,
                                    "background_id": "demo_bg",
                                    "camera": {"zoom_start": 1.0, "zoom_end": 1.08},
                                    "dialogue": [
                                        {
                                            "speaker_id": "narrator",
                                            "pose_id": "demo_pose",
                                            "text": dialogue_text,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                }
            ],
        }


def _select_render_backend(
    resolved_assets: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    prefer_anicraft: bool = True,
) -> IRenderBackend:
    choice = os.getenv("STORYFORGE_RENDER_BACKEND", "auto").strip().lower() or "auto"
    ffmpeg_backend = PythonFFmpegRenderer(
        assets_dir=resolved_assets,
        width=width,
        height=height,
        fps=fps,
        video_codec=detect_best_video_codec(),
    )
    if choice == "ffmpeg":
        return ffmpeg_backend
    cli_path = detect_anicraft_cli()
    if choice == "anicraft":
        if cli_path is None:
            raise StudioPluginError(
                "AniCraft CLI not found. Install AniCraft or set ANICRAFT_CLI_PATH.",
                provider="anicraft",
                retryable=False,
            )
        return AniCraftRenderBackend(
            cli_path=cli_path,
            assets_dir=resolved_assets,
            width=width,
            height=height,
            fps=fps,
            fallback_muxer=ffmpeg_backend,
        )
    if prefer_anicraft and cli_path is not None:
        return AniCraftRenderBackend(
            cli_path=cli_path,
            assets_dir=resolved_assets,
            width=width,
            height=height,
            fps=fps,
            fallback_muxer=ffmpeg_backend,
        )
    return ffmpeg_backend


def create_offline_facade(
    work_dir: Path,
    *,
    width: int = 1920,
    height: int = 1080,
    fps: int = 24,
    renderer_override: IRenderBackend | None = None,
) -> tuple[StudioEngineFacade, SQLiteCheckpointCaretaker]:
    """Wire generic offline adapters into the application facade."""
    assets_dir = work_dir / "assets"
    images = ProceduralImageAdapter()
    background_path = assets_dir / "demo_bg.png"
    pose_path = assets_dir / "demo_pose.png"
    if not background_path.is_file():
        images.generate_background(
            "Generic layered offline story background",
            width=width,
            height=height,
            output_path=background_path,
        )
    if not pose_path.is_file():
        images.generate_pose_sheet(
            "Generic geometric story character",
            poses=("demo_pose",),
            output_dir=assets_dir,
        )

    store = SQLiteCheckpointCaretaker(work_dir / "checkpoints.db")
    story_pipeline = StoryPipeline(
        llm=OfflineDemoLLMProvider(),
        checkpoint_store=store,
    )
    renderer: IRenderBackend
    if renderer_override is not None:
        renderer = renderer_override
    else:
        selected_backend = _select_render_backend(
            assets_dir,
            width=width,
            height=height,
            fps=fps,
            prefer_anicraft=False,
        )
        renderer = ContentAddressedRenderProxy(
            inner=selected_backend,
            cache_dir=work_dir / "render_cache",
            assets_dir=assets_dir,
        )
    render_orchestrator = ParallelRenderOrchestrator(
        tts=SilentWavTTSAdapter(),
        lipsync=HeuristicLipSyncAdapter(),
        renderer=renderer,
        checkpoint_store=store,
    )
    facade = StudioEngineFacade(
        story_pipeline=story_pipeline,
        render_orchestrator=render_orchestrator,
        checkpoint_store=store,
        work_dir=work_dir,
    )
    return facade, store


def _select_live_tts(stack: ExitStack) -> ITTSProvider:
    tts_provider = os.getenv("STORYFORGE_TTS_PROVIDER", "edge").strip().lower() or "edge"
    if tts_provider == "edge":
        return EdgeTTSAdapter()
    if tts_provider == "gemini":
        tts_model = os.getenv("STORYFORGE_TTS_MODEL")
        tts = GeminiTTSAdapter(model=tts_model) if tts_model else GeminiTTSAdapter()
        stack.callback(tts.close)
        return tts
    if tts_provider == "silent":
        return SilentWavTTSAdapter()
    raise ValueError(f"Unsupported TTS provider: {tts_provider}")


def _select_live_image_gen(llm_model: str | None, stack: ExitStack) -> IImageGenStrategy:
    image_provider = os.getenv("STORYFORGE_IMAGE_PROVIDER", "svg").strip().lower() or "svg"
    if image_provider == "svg":
        svg_model = os.getenv("STORYFORGE_SVG_MODEL") or llm_model
        svg_gen = (
            GeminiSvgBackgroundAdapter(model=svg_model)
            if svg_model
            else GeminiSvgBackgroundAdapter()
        )
        stack.callback(svg_gen.close)
        return svg_gen
    if image_provider == "gemini":
        image_model = os.getenv("STORYFORGE_IMAGE_MODEL")
        nano_gen = (
            NanoBananaImageAdapter(model=image_model)
            if image_model
            else NanoBananaImageAdapter()
        )
        stack.callback(nano_gen.close)
        return nano_gen
    if image_provider == "procedural":
        return ProceduralImageAdapter()
    raise ValueError(f"Unsupported image provider: {image_provider}")


def create_live_facade(
    work_dir: Path,
    *,
    assets_dir: Path | None = None,
    renderer_override: IRenderBackend | None = None,
) -> tuple[StudioEngineFacade, ExitStack]:
    """Wire environment-selected hosted LLM/TTS providers for live rendering."""
    _load_dotenv()
    stack = ExitStack()
    try:
        store = SQLiteCheckpointCaretaker(work_dir / "checkpoints.db")
        stack.callback(store.close)
        provider_name = os.getenv("STORYFORGE_LLM_PROVIDER", "gemini").strip().lower()
        llm_model = os.getenv("STORYFORGE_LLM_MODEL")
        llm: GeminiLLMAdapter | NemotronLLMAdapter
        if provider_name == "nemotron":
            llm = (
                NemotronLLMAdapter(model=llm_model)
                if llm_model
                else NemotronLLMAdapter()
            )
        elif provider_name == "gemini":
            llm = GeminiLLMAdapter(model=llm_model) if llm_model else GeminiLLMAdapter()
        else:
            raise ValueError(f"Unsupported LLM provider: {provider_name}")
        stack.callback(llm.close)

        tts = _select_live_tts(stack)
        image_gen = _select_live_image_gen(llm_model, stack)
        lipsync: ILipSyncEngine = (
            RhubarbLipSyncAdapter()
            if shutil.which("rhubarb") is not None
            else HeuristicLipSyncAdapter()
        )
        resolved_assets = assets_dir or work_dir / "assets"
        renderer: IRenderBackend
        if renderer_override is not None:
            renderer = renderer_override
        else:
            renderer = ContentAddressedRenderProxy(
                inner=_select_render_backend(resolved_assets),
                cache_dir=work_dir / "render_cache",
                assets_dir=resolved_assets,
            )

        llm_proxy = CachingRetryLLMProxy(inner=llm, cache_dir=work_dir / "llm_cache")
        story_pipeline = StoryPipeline(llm=llm_proxy, checkpoint_store=store)
        render_orchestrator = ParallelRenderOrchestrator(
            tts=tts,
            lipsync=lipsync,
            renderer=renderer,
            checkpoint_store=store,
            image_gen=image_gen,
            assets_dir=resolved_assets,
        )
        facade = StudioEngineFacade(
            story_pipeline=story_pipeline,
            render_orchestrator=render_orchestrator,
            checkpoint_store=store,
            work_dir=work_dir,
        )
        return facade, stack
    except Exception:
        stack.close()
        raise
