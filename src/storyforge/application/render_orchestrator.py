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
    ILipSyncEngine,
    IRenderBackend,
    ITTSProvider,
    RenderChunkResult,
    SynthesizedAudio,
)

_AudioJob = tuple[str, str, Path, str]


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
            audio_results, total_visemes = self._synthesize_dialogue(
                scenes,
                episode_ir.title,
                work_dir,
            )
            master_audio_path = work_dir / "master_audio.wav"
            self._concatenate_wavs(
                tuple(audio.audio_path for audio in audio_results),
                master_audio_path,
            )
            context.mark_voiced()
            self._save_checkpoint(context)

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

    def _synthesize_dialogue(
        self,
        scenes: tuple[SceneIR, ...],
        episode_title: str,
        work_dir: Path,
    ) -> tuple[tuple[SynthesizedAudio, ...], int]:
        audio_dir = work_dir / "audio"
        audio_dir.mkdir(parents=True, exist_ok=True)
        jobs: list[_AudioJob] = []
        for scene in scenes:
            for shot in scene.shots:
                for index, line in enumerate(shot.dialogue):
                    output_path = audio_dir / f"{scene.scene_id}_{shot.shot_id}_{index}.wav"
                    jobs.append((line.text, line.speaker_id, output_path, line.emotion))
        if not jobs:
            jobs.append(
                (
                    episode_title,
                    "narrator",
                    audio_dir / "fallback_narration.wav",
                    "neutral",
                )
            )
        with ThreadPoolExecutor(max_workers=self._max_tts_concurrency) as executor:
            futures = [executor.submit(self._run_audio_job, job) for job in jobs]
            completed = tuple(future.result() for future in futures)
        return tuple(item[0] for item in completed), sum(item[1] for item in completed)

    def _run_audio_job(self, job: _AudioJob) -> tuple[SynthesizedAudio, int]:
        text, voice_id, output_path, emotion = job
        with self._tts_semaphore:
            audio = self._tts.synthesize_dialogue(
                text,
                voice_id=voice_id,
                output_path=output_path,
                emotion=emotion,
            )
            viseme_count = len(self._lipsync.extract_visemes(audio.audio_path))
        return audio, viseme_count

    def _concatenate_wavs(
        self,
        audio_paths: tuple[Path, ...],
        output_path: Path,
    ) -> None:
        if not audio_paths:
            raise StudioPluginError(
                "No synthesized WAV files available for master audio.",
                provider=self._PROVIDER,
                retryable=False,
            )
        try:
            with wave.open(str(audio_paths[0]), "rb") as first_audio:
                sample_rate = first_audio.getframerate()
            output_path.parent.mkdir(parents=True, exist_ok=True)
            with wave.open(str(output_path), "wb") as master_audio:
                master_audio.setnchannels(1)
                master_audio.setsampwidth(2)
                master_audio.setframerate(sample_rate)
                for audio_path in audio_paths:
                    self._append_pcm(master_audio, audio_path, sample_rate)
        except (OSError, EOFError, wave.Error) as err:
            raise StudioPluginError(
                f"Unable to concatenate synthesized WAV files: {err}",
                provider=self._PROVIDER,
                retryable=False,
            ) from err

    @staticmethod
    def _append_pcm(master_audio: wave.Wave_write, audio_path: Path, sample_rate: int) -> None:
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
            master_audio.writeframes(source.readframes(source.getnframes()))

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
