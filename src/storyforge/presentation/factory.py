"""Composition root for fully offline StoryForge demos and CLI workflows."""
from __future__ import annotations

from pathlib import Path

from storyforge.application.render_orchestrator import ParallelRenderOrchestrator
from storyforge.application.story_pipeline import StoryPipeline
from storyforge.application.studio_facade import StudioEngineFacade
from storyforge.domain.protocols import ILLMProvider, IRenderBackend
from storyforge.infrastructure.checkpoint_store import SQLiteCheckpointCaretaker
from storyforge.infrastructure.ffmpeg_renderer import PythonFFmpegRenderer
from storyforge.infrastructure.frame_pipe import detect_best_video_codec
from storyforge.infrastructure.image_adapters import ProceduralImageAdapter
from storyforge.infrastructure.lipsync_adapters import HeuristicLipSyncAdapter
from storyforge.infrastructure.render_cache import ContentAddressedRenderProxy
from storyforge.infrastructure.voice_adapters import SilentWavTTSAdapter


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
        ffmpeg_renderer = PythonFFmpegRenderer(
            assets_dir=assets_dir,
            video_codec=detect_best_video_codec(),
            fps=fps,
            width=width,
            height=height,
        )
        renderer = ContentAddressedRenderProxy(
            inner=ffmpeg_renderer,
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
