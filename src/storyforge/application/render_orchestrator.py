"""Application orchestration for voice, parallel rendering, and mastering."""
from __future__ import annotations

import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from storyforge.application.state_machine import EpisodeContext
from storyforge.application.story_pipeline import ICheckpointStore
from storyforge.domain.errors import InvalidStateTransitionError, StudioPluginError
from storyforge.domain.ir import EpisodeIR, SceneIR
from storyforge.domain.protocols import (
    IImageGenStrategy,
    ILipSyncEngine,
    IRenderBackend,
    ITTSProvider,
    RenderChunkResult,
    SynthesizedAudio,
)

_AudioJob = tuple[tuple[str, str] | None, str, str, Path, str]


@dataclass(frozen=True, slots=True)
class EpisodeRenderResult:
    """Completed Stages 4-6 output and process metadata."""

    episode_id: str
    output_video_path: Path
    master_audio_path: Path
    chunk_results: tuple[RenderChunkResult, ...]
    total_visemes: int
    state_name: str


class ParallelRenderOrchestrator:
    """Drive an approved episode through VOICED, RENDERED, and MASTERED."""

    _PROVIDER = "render_orchestrator"

    def __init__(
        self,
        *,
        tts: ITTSProvider,
        lipsync: ILipSyncEngine,
        renderer: IRenderBackend,
        checkpoint_store: ICheckpointStore | None = None,
        image_gen: IImageGenStrategy | None = None,
        assets_dir: Path | None = None,
        max_workers: int = 4,
        max_tts_concurrency: int = 8,
    ) -> None:
        if max_workers < 1:
            raise ValueError("max_workers must be at least 1")
        if max_tts_concurrency < 1:
            raise ValueError("max_tts_concurrency must be at least 1")
        self._tts = tts
        self._lipsync = lipsync
        self._renderer = renderer
        self._checkpoint_store = checkpoint_store
        self._image_gen = image_gen
        self._assets_dir = assets_dir
        self._max_workers = max_workers
        self._max_tts_concurrency = max_tts_concurrency
        self._tts_semaphore = threading.BoundedSemaphore(max_tts_concurrency)

    def render_episode(
        self,
        context: EpisodeContext,
        *,
        work_dir: Path,
        output_video_path: Path,
    ) -> EpisodeRenderResult:
        """Execute voice synthesis, parallel chunk rendering, and final muxing."""
        if context.state.name != "APPROVED" or context.episode_ir is None:
            raise InvalidStateTransitionError(
                "Episode must be APPROVED with compiled IR before rendering.",
                provider=self._PROVIDER,
            )
        episode_ir = context.episode_ir
        scenes = self._collect_scenes(episode_ir)
        try:
            shot_audio, fallback_path, total_visemes = self._synthesize_dialogue(
                scenes,
                episode_ir.title,
                work_dir,
            )
            master_audio_path = work_dir / "master_audio.wav"
            self._assemble_shot_aligned_wav(
                scenes,
                shot_audio,
                fallback_path,
                master_audio_path,
            )
            context.mark_voiced()
            self._save_checkpoint(context)

            self._ensure_scene_backgrounds(scenes, episode_ir)
            chunk_results = self._render_chunks(scenes, work_dir)
            context.mark_rendered()
            self._save_checkpoint(context)

            self._renderer.mux_master_video(
                tuple(result.chunk_path for result in chunk_results),
                master_audio=master_audio_path,
                output_path=output_video_path,
            )
            context.mark_mastered()
            self._save_checkpoint(context)
            return EpisodeRenderResult(
                episode_id=context.episode_id,
                output_video_path=output_video_path,
                master_audio_path=master_audio_path,
                chunk_results=chunk_results,
                total_visemes=total_visemes,
                state_name=context.state.name,
            )
        except StudioPluginError as err:
            context.fail(str(err))
            self._save_checkpoint(context)
            raise

    @staticmethod
    def _collect_scenes(episode_ir: EpisodeIR) -> tuple[SceneIR, ...]:
        return tuple(scene for act in episode_ir.acts for scene in act.scenes)

    def _ensure_scene_backgrounds(
        self,
        scenes: tuple[SceneIR, ...],
        episode_ir: EpisodeIR,
    ) -> None:
        if self._image_gen is None or self._assets_dir is None:
            return
        self._assets_dir.mkdir(parents=True, exist_ok=True)
        seen: set[str] = set()
        for scene in scenes:
            for shot in scene.shots:
                bg_id = shot.background_id
                if not bg_id.strip() or bg_id in seen:
                    continue
                if any(token in bg_id for token in ("/", "\\", "..")):
                    continue
                seen.add(bg_id)
                target_svg = self._assets_dir / f"{bg_id}.svg"
                target_png = self._assets_dir / f"{bg_id}.png"
                if target_svg.is_file() or target_png.is_file():
                    continue
                self._image_gen.generate_background(
                    prompt=(
                        f"2D animated background scene, {episode_ir.style_pack_id} style, "
                        f"{bg_id.replace('_', ' ')}, clean composition, no text"
                    ),
                    width=1920,
                    height=1080,
                    output_path=target_png,
                )

    def _synthesize_dialogue(
        self,
        scenes: tuple[SceneIR, ...],
        episode_title: str,
        work_dir: Path,
    ) -> tuple[dict[tuple[str, str], list[Path]], Path | None, int]:
        audio_dir = work_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[_AudioJob] = []
        for scene in scenes:
            for shot in scene.shots:
                for index, line in enumerate(shot.dialogue):
                    output_path = audio_dir / f"{scene.scene_id}_{shot.shot_id}_{index}.wav"
                    jobs.append(
                        (
                            (scene.scene_id, shot.shot_id),
                            line.text,
                            line.speaker_id,
                            output_path,
                            line.emotion,
                        )
                    )
        if not jobs:
            jobs.append(
                (
                    None,
                    episode_title,
                    "narrator",
                    audio_dir / "fallback_narration.wav",
                    "neutral",
                )
            )
        with ThreadPoolExecutor(max_workers=self._max_tts_concurrency) as executor:
            futures = [executor.submit(self._run_audio_job, job) for job in jobs]
            completed = tuple(future.result() for future in futures)

        shot_audio: dict[tuple[str, str], list[Path]] = {}
        fallback_path: Path | None = None
        for job, (audio, _visemes) in zip(jobs, completed, strict=True):
            shot_key = job[0]
            if shot_key is None:
                fallback_path = audio.audio_path
            else:
                shot_audio.setdefault(shot_key, []).append(audio.audio_path)
        return shot_audio, fallback_path, sum(item[1] for item in completed)

    def _run_audio_job(self, job: _AudioJob) -> tuple[SynthesizedAudio, int]:
        _shot_key, text, voice_id, output_path, emotion = job
        with self._tts_semaphore:
            audio = self._tts.synthesize_dialogue(
                text,
                voice_id=voice_id,
                output_path=output_path,
                emotion=emotion,
            )
            viseme_count = len(self._lipsync.extract_visemes(audio.audio_path))
        return audio, viseme_count

    def _assemble_shot_aligned_wav(
        self,
        scenes: tuple[SceneIR, ...],
        shot_audio: dict[tuple[str, str], list[Path]],
        fallback_path: Path | None,
        output_path: Path,
    ) -> None:
        all_paths = (
            [fallback_path]
            if fallback_path is not None
            else [
                path
                for scene in scenes
                for shot in scene.shots
                for path in shot_audio.get((scene.scene_id, shot.shot_id), ())
            ]
        )
        if not all_paths:
            raise StudioPluginError(
                "No synthesized WAV files available for master audio.",
                provider=self._PROVIDER,
                retryable=False,
            )
        try:
            with wave.open(str(all_paths[0]), "rb") as first_audio:
                sample_rate = first_audio.getframerate()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(output_path), "wb") as master_audio:
                master_audio.setnchannels(1)
                master_audio.setsampwidth(2)
                master_audio.setframerate(sample_rate)
                self._write_aligned_frames(
                    master_audio,
                    scenes,
                    shot_audio,
                    fallback_path,
                    sample_rate,
                )
        except (OSError, EOFError, wave.Error) as err:
            raise StudioPluginError(
                f"Unable to concatenate synthesized WAV files: {err}",
                provider=self._PROVIDER,
                retryable=False,
            ) from err

    def _write_aligned_frames(
        self,
        master_audio: wave.Wave_write,
        scenes: tuple[SceneIR, ...],
        shot_audio: dict[tuple[str, str], list[Path]],
        fallback_path: Path | None,
        sample_rate: int,
    ) -> None:
        if fallback_path is not None:
            written = self._append_pcm(master_audio, fallback_path, sample_rate)
            total_duration = sum(shot.duration_sec for scene in scenes for shot in scene.shots)
            pad_frames = round(total_duration * sample_rate) - written
            if pad_frames > 0:
                master_audio.writeframes(b"\x00\x00" * pad_frames)
            return

        for scene in scenes:
            for shot in scene.shots:
                written = 0
                for audio_path in shot_audio.get((scene.scene_id, shot.shot_id), ()):
                    written += self._append_pcm(master_audio, audio_path, sample_rate)
                pad_frames = round(shot.duration_sec * sample_rate) - written
                if pad_frames > 0:
                    master_audio.writeframes(b"\x00\x00" * pad_frames)

    @staticmethod
    def _append_pcm(master_audio: wave.Wave_write, audio_path: Path, sample_rate: int) -> int:
        with wave.open(str(audio_path), "rb") as source:
            if (
                source.getnchannels() != 1
                or source.getsampwidth() != 2
                or source.getframerate() != sample_rate
            ):
                raise StudioPluginError(
                    f"Incompatible PCM WAV format: {audio_path}",
                    provider=ParallelRenderOrchestrator._PROVIDER,
                    retryable=False,
                )
            frame_count = source.getnframes()
            master_audio.writeframes(source.readframes(frame_count))
            return frame_count

    def _render_chunks(
        self,
        scenes: tuple[SceneIR, ...],
        work_dir: Path,
    ) -> tuple[RenderChunkResult, ...]:
        chunk_dir = work_dir / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(max_workers=self._max_workers) as executor:
            futures = [
                executor.submit(
                    self._renderer.render_scene_chunk,
                    scene.model_dump(mode="json"),
                    output_path=chunk_dir / f"{index:04d}_{scene.scene_id}.mp4",
                )
                for index, scene in enumerate(scenes)
            ]
            return tuple(future.result() for future in futures)

    def _save_checkpoint(self, context: EpisodeContext) -> None:
        if self._checkpoint_store is not None:
            self._checkpoint_store.save(context)
