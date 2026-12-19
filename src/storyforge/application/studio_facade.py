"""Application-only facade for drafting, approving, rendering, and status."""
from __future__ import annotations

from pathlib import Path

from storyforge.application.render_orchestrator import (
    EpisodeRenderResult,
    ParallelRenderOrchestrator,
)
from storyforge.application.state_machine import EpisodeContext
from storyforge.application.story_pipeline import (
    CompiledEpisodeResult,
    DraftScriptResult,
    ICheckpointListingStore,
    ICheckpointStore,
    StoryPipeline,
)
from storyforge.domain.errors import StudioPluginError
from storyforge.domain.ir import EpisodeIR


class StudioEngineFacade:
    """Provide a small unified interface over the application pipelines."""

    def __init__(
        self,
        *,
        story_pipeline: StoryPipeline,
        render_orchestrator: ParallelRenderOrchestrator,
        checkpoint_store: ICheckpointStore,
        work_dir: Path,
    ) -> None:
        self._story_pipeline = story_pipeline
        self._render_orchestrator = render_orchestrator
        self._checkpoint_store = checkpoint_store
        self._work_dir = work_dir

    def draft_story(
        self,
        *,
        episode_id: str,
        raw_story: str,
        target_minutes: int = 15,
    ) -> DraftScriptResult:
        """Draft and checkpoint a formatted story script."""
        return self._story_pipeline.draft_script(
            episode_id,
            raw_story,
            target_minutes=target_minutes,
        )

    def approve_and_compile(
        self,
        *,
        episode_id: str,
        approver: str,
        edited_script: str,
        style_pack_id: str = "pebble-chibi",
    ) -> CompiledEpisodeResult:
        """Approve a draft and compile it into validated episode IR."""
        context = self._load_context(episode_id)
        approved = self._story_pipeline.approve_script(
            context,
            approver=approver,
            edited_script=edited_script,
        )
        return self._story_pipeline.compile_to_ir(
            context,
            approved,
            style_pack_id=style_pack_id,
        )

    def render_episode(
        self,
        *,
        episode_id: str,
        output_video_path: Path,
    ) -> EpisodeRenderResult:
        """Render a previously approved and compiled episode."""
        context = self._load_context(episode_id)
        return self._render_orchestrator.render_episode(
            context,
            work_dir=self._work_dir / episode_id,
            output_video_path=output_video_path,
        )

    def get_status(self, episode_id: str) -> dict[str, object]:
        """Return serializable lifecycle and approval status."""
        context = self._load_context(episode_id)
        return {
            "episode_id": context.episode_id,
            "state": context.state.name,
            "history": list(context.history),
            "approved_by": context.approved_by,
            "failure_reason": context.failure_reason,
            "has_ir": context.episode_ir is not None,
        }

    def list_episodes(self) -> list[dict[str, object]]:
        """List checkpoint summaries when the store supports listing."""
        if isinstance(self._checkpoint_store, ICheckpointListingStore):
            return self._checkpoint_store.list_summaries()
        return []

    def get_storyboard(self, episode_id: str) -> dict[str, object]:
        """Return a serializable storyboard projection for an episode."""
        context = self._load_context(episode_id)
        episode_ir = context.episode_ir
        if episode_ir is None:
            return {
                "episode_id": episode_id,
                "state": context.state.name,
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
        acts, shot_count, total_duration = _project_acts(episode_ir)
        return {
            "episode_id": episode_id,
            "state": context.state.name,
            "has_ir": True,
            "title": episode_ir.title,
            "style_pack_id": episode_ir.style_pack_id,
            "fps": episode_ir.fps,
            "width": episode_ir.width,
            "height": episode_ir.height,
            "total_duration_sec": round(total_duration, 3),
            "shot_count": shot_count,
            "acts": acts,
        }

    def _load_context(self, episode_id: str) -> EpisodeContext:
        context = self._checkpoint_store.load(episode_id)
        if context is None:
            raise StudioPluginError(
                f"Episode checkpoint not found: {episode_id}",
                provider="studio_facade",
                retryable=False,
            )
        return context


def _project_acts(episode_ir: EpisodeIR) -> tuple[list[dict[str, object]], int, float]:
    acts: list[dict[str, object]] = []
    shot_count = 0
    total_duration = 0.0
    for act in episode_ir.acts:
        scenes: list[dict[str, object]] = []
        for scene in act.scenes:
            shots: list[dict[str, object]] = []
            for shot in scene.shots:
                shot_count += 1
                total_duration += shot.duration_sec
                shots.append(
                    {
                        "shot_id": shot.shot_id,
                        "duration_sec": shot.duration_sec,
                        "background_id": shot.background_id,
                        "camera": {
                            "zoom_start": shot.camera.zoom_start,
                            "zoom_end": shot.camera.zoom_end,
                        },
                        "dialogue": [
                            {
                                "speaker_id": line.speaker_id,
                                "emotion": line.emotion,
                                "pose_id": line.pose_id,
                                "text": line.text,
                            }
                            for line in shot.dialogue
                        ],
                    }
                )
            scenes.append({"scene_id": scene.scene_id, "shots": shots})
        acts.append({"act_number": act.act_number, "title": act.title, "scenes": scenes})
    return acts, shot_count, total_duration
