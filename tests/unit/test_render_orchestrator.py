"""Integration-style unit tests for application render orchestration."""
from __future__ import annotations

import threading
import time
import wave
from pathlib import Path

import pytest

from storyforge.application.render_orchestrator import ParallelRenderOrchestrator
from storyforge.application.state_machine import EpisodeContext
from storyforge.domain.errors import InvalidStateTransitionError, RenderBackendError
from storyforge.domain.ir import (
    ActIR,
    DialogueLineIR,
    EpisodeIR,
    SceneIR,
    ShotIR,
)
from storyforge.domain.protocols import (
    CharacterRigManifest,
    IImageGenStrategy,
    IRenderBackend,
    ITTSProvider,
    RenderChunkResult,
    SynthesizedAudio,
)
from storyforge.infrastructure.checkpoint_store import SQLiteCheckpointCaretaker
from storyforge.infrastructure.lipsync_adapters import HeuristicLipSyncAdapter
from storyforge.infrastructure.voice_adapters import SilentWavTTSAdapter


def _scene(scene_id: str, shot_id: str, dialogue_texts: tuple[str, ...]) -> SceneIR:
    return SceneIR(
        scene_id=scene_id,
        shots=(
            ShotIR(
                shot_id=shot_id,
                duration_sec=1.0,
                background_id="background",
                dialogue=tuple(
                    DialogueLineIR(
                        speaker_id="narrator",
                        text=text,
                        pose_id="hero",
                    )
                    for text in dialogue_texts
                ),
            ),
        ),
    )


def _episode_ir(
    *,
    with_dialogue: bool = True,
    texts: tuple[str, str, str, str] = ("first", "second", "third", "fourth"),
) -> EpisodeIR:
    first_texts = texts[:2] if with_dialogue else ()
    second_texts = texts[2:3] if with_dialogue else ()
    third_texts = texts[3:4] if with_dialogue else ()
    return EpisodeIR(
        episode_id="episode-1",
        title="Offline Episode",
        style_pack_id="generic-pack",
        acts=(
            ActIR(
                act_number=1,
                title="Act One",
                scenes=(
                    _scene("scene-a", "shot-a1", first_texts),
                    _scene("scene-b", "shot-b1", second_texts),
                ),
            ),
            ActIR(
                act_number=2,
                title="Act Two",
                scenes=(_scene("scene-c", "shot-c1", third_texts),),
            ),
        ),
    )


def _approved_context(episode_ir: EpisodeIR | None) -> EpisodeContext:
    context = EpisodeContext(episode_id="episode-1", episode_ir=episode_ir)
    context.approve("reviewer")
    return context


def _orchestrator(
    renderer: IRenderBackend,
    *,
    checkpoint_store: SQLiteCheckpointCaretaker | None = None,
    max_workers: int = 3,
) -> ParallelRenderOrchestrator:
    return ParallelRenderOrchestrator(
        tts=SilentWavTTSAdapter(),
        lipsync=HeuristicLipSyncAdapter(),
        renderer=renderer,
        checkpoint_store=checkpoint_store,
        max_workers=max_workers,
    )


def _read_wav_frames(audio_path: Path) -> bytes:
    with wave.open(str(audio_path), "rb") as audio_file:
        return audio_file.readframes(audio_file.getnframes())


class FakeRenderBackend(IRenderBackend):
    """File-producing fake with controllable delays and failure injection."""

    def __init__(self, *, failing_scene: str | None = None) -> None:
        self._failing_scene = failing_scene
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        self.mux_calls: list[tuple[tuple[Path, ...], Path, Path]] = []

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        scene_id = str(scene_ir["scene_id"])
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            time.sleep(0.05 if scene_id == "scene-a" else 0.01)
            if scene_id == self._failing_scene:
                raise RenderBackendError(
                    "simulated render failure",
                    provider="fake_renderer",
                )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(f"chunk:{scene_id}".encode())
            return RenderChunkResult(
                chunk_path=output_path,
                duration_ms=1000,
                frame_count=24,
                metadata={"scene_id": scene_id},
            )
        finally:
            with self._lock:
                self._active -= 1

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        self.mux_calls.append((chunk_paths, master_audio, output_path))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(b"master-video")
        return output_path


class DelayedTTSAdapter(ITTSProvider):
    """Offline TTS wrapper that forces dialogue jobs to finish out of order."""

    def __init__(self) -> None:
        self._inner = SilentWavTTSAdapter()
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        self.completion_order: list[str] = []

    def synthesize_dialogue(
        self,
        text: str,
        *,
        voice_id: str,
        output_path: Path,
        emotion: str = "neutral",
    ) -> SynthesizedAudio:
        with self._lock:
            self._active += 1
            self.max_active = max(self.max_active, self._active)
        try:
            time.sleep(0.08 if text == "first" else 0.01)
            result = self._inner.synthesize_dialogue(
                text,
                voice_id=voice_id,
                output_path=output_path,
                emotion=emotion,
            )
            with self._lock:
                self.completion_order.append(text)
            return result
        finally:
            with self._lock:
                self._active -= 1


class TestParallelRenderOrchestrator:
    def test_full_pipeline_preserves_chunk_order_concatenates_audio_and_checkpoints(
        self,
        tmp_path: Path,
    ) -> None:
        context = _approved_context(_episode_ir())
        renderer = FakeRenderBackend()
        work_dir = tmp_path / "work"
        output_video_path = tmp_path / "final" / "episode.mp4"
        with SQLiteCheckpointCaretaker(tmp_path / "checkpoints.db") as checkpoint_store:
            result = _orchestrator(renderer, checkpoint_store=checkpoint_store).render_episode(
                context,
                work_dir=work_dir,
                output_video_path=output_video_path,
            )
            persisted = checkpoint_store.load("episode-1")

        expected_audio_paths = tuple(
            work_dir / "audio" / filename
            for filename in (
                "scene-a_shot-a1_0.wav",
                "scene-a_shot-a1_1.wav",
                "scene-b_shot-b1_0.wav",
                "scene-c_shot-c1_0.wav",
            )
        )
        assert all(path.is_file() for path in expected_audio_paths)
        half_shot_silence = b"\x00\x00" * 12000
        expected_frames = (
            _read_wav_frames(expected_audio_paths[0])
            + _read_wav_frames(expected_audio_paths[1])
            + _read_wav_frames(expected_audio_paths[2])
            + half_shot_silence
            + _read_wav_frames(expected_audio_paths[3])
            + half_shot_silence
        )
        with wave.open(str(result.master_audio_path), "rb") as master_audio:
            assert master_audio.getnchannels() == 1
            assert master_audio.getsampwidth() == 2
            assert master_audio.getframerate() == 24000
            assert master_audio.getnframes() == 72000
            assert master_audio.readframes(72000) == expected_frames

        assert result.episode_id == "episode-1"
        assert result.output_video_path == output_video_path
        assert result.master_audio_path == work_dir / "master_audio.wav"
        assert result.total_visemes == 20
        assert result.state_name == "MASTERED"
        assert tuple(path.chunk_path.name for path in result.chunk_results) == (
            "0000_scene-a.mp4",
            "0001_scene-b.mp4",
            "0002_scene-c.mp4",
        )
        assert renderer.max_active >= 2
        assert len(renderer.mux_calls) == 1
        mux_chunks, mux_audio, mux_output = renderer.mux_calls[0]
        assert mux_chunks == tuple(chunk.chunk_path for chunk in result.chunk_results)
        assert mux_audio == result.master_audio_path
        assert mux_output == output_video_path
        assert context.state.name == "MASTERED"
        assert context.history == ("DRAFT", "APPROVED", "VOICED", "RENDERED", "MASTERED")
        assert persisted is not None
        assert persisted.state.name == "MASTERED"
        assert persisted.history == context.history

    @pytest.mark.parametrize(
        ("include_ir", "approve"),
        [(True, False), (False, True)],
    )
    def test_rejects_unapproved_or_missing_ir(
        self,
        include_ir: bool,
        approve: bool,
        tmp_path: Path,
    ) -> None:
        episode_ir = _episode_ir() if include_ir else None
        context = EpisodeContext(episode_id="episode-1", episode_ir=episode_ir)
        if approve:
            context.approve("reviewer")

        with pytest.raises(InvalidStateTransitionError) as exc_info:
            _orchestrator(FakeRenderBackend()).render_episode(
                context,
                work_dir=tmp_path / "work",
                output_video_path=tmp_path / "episode.mp4",
            )

        assert exc_info.value.provider == "render_orchestrator"
        assert context.state.name == ("APPROVED" if approve else "DRAFT")

    def test_renderer_failure_marks_failed_persists_and_reraises(
        self,
        tmp_path: Path,
    ) -> None:
        context = _approved_context(_episode_ir())
        renderer = FakeRenderBackend(failing_scene="scene-b")
        with SQLiteCheckpointCaretaker(tmp_path / "checkpoints.db") as checkpoint_store:
            with pytest.raises(RenderBackendError, match="simulated render failure"):
                _orchestrator(renderer, checkpoint_store=checkpoint_store).render_episode(
                    context,
                    work_dir=tmp_path / "work",
                    output_video_path=tmp_path / "episode.mp4",
                )
            persisted = checkpoint_store.load("episode-1")

        assert context.state.name == "FAILED"
        assert context.failure_reason is not None
        assert "simulated render failure" in context.failure_reason
        assert context.history[-2:] == ("VOICED", "FAILED")
        assert persisted is not None
        assert persisted.state.name == "FAILED"
        assert persisted.failure_reason == context.failure_reason
        assert renderer.mux_calls == []

    def test_zero_dialogue_uses_fallback_narration(self, tmp_path: Path) -> None:
        context = _approved_context(_episode_ir(with_dialogue=False))
        renderer = FakeRenderBackend()
        work_dir = tmp_path / "work"

        result = _orchestrator(renderer).render_episode(
            context,
            work_dir=work_dir,
            output_video_path=tmp_path / "episode.mp4",
        )

        fallback_path = work_dir / "audio" / "fallback_narration.wav"
        assert fallback_path.is_file()
        fallback_frames = _read_wav_frames(fallback_path)
        with wave.open(str(result.master_audio_path), "rb") as master_audio:
            assert master_audio.getnframes() == 72000
            master_frames = master_audio.readframes(72000)
        assert master_frames.startswith(fallback_frames)
        assert master_frames[len(fallback_frames) :] == b"\x00\x00" * (
            72000 - len(fallback_frames) // 2
        )
        assert result.total_visemes == 7

    def test_concurrent_tts_preserves_dialogue_audio_order(self, tmp_path: Path) -> None:
        context = _approved_context(
            _episode_ir(texts=("first", "bbbbbbbbbb", "third", "fourth"))
        )
        tts = DelayedTTSAdapter()
        work_dir = tmp_path / "work"
        orchestrator = ParallelRenderOrchestrator(
            tts=tts,
            lipsync=HeuristicLipSyncAdapter(),
            renderer=FakeRenderBackend(),
            max_tts_concurrency=3,
        )

        result = orchestrator.render_episode(
            context,
            work_dir=work_dir,
            output_video_path=tmp_path / "episode.mp4",
        )

        audio_paths = tuple(
            work_dir / "audio" / filename
            for filename in (
                "scene-a_shot-a1_0.wav",
                "scene-a_shot-a1_1.wav",
                "scene-b_shot-b1_0.wav",
                "scene-c_shot-c1_0.wav",
            )
        )
        half_shot_silence = b"\x00\x00" * 12000
        expected_frames = (
            _read_wav_frames(audio_paths[0])
            + _read_wav_frames(audio_paths[1])
            + _read_wav_frames(audio_paths[2])
            + half_shot_silence
            + _read_wav_frames(audio_paths[3])
            + half_shot_silence
        )
        assert _read_wav_frames(result.master_audio_path) == expected_frames
        assert tts.max_active >= 2
        assert tts.completion_order[0] != "first"
        assert result.total_visemes == 20

    @pytest.mark.parametrize("max_tts_concurrency", [0, -1])
    def test_invalid_max_tts_concurrency(self, max_tts_concurrency: int) -> None:
        with pytest.raises(ValueError, match="max_tts_concurrency"):
            ParallelRenderOrchestrator(
                tts=SilentWavTTSAdapter(),
                lipsync=HeuristicLipSyncAdapter(),
                renderer=FakeRenderBackend(),
                max_tts_concurrency=max_tts_concurrency,
            )

    @pytest.mark.parametrize("max_workers", [0, -1])
    def test_invalid_max_workers(self, max_workers: int) -> None:
        with pytest.raises(ValueError, match="max_workers"):
            ParallelRenderOrchestrator(
                tts=SilentWavTTSAdapter(),
                lipsync=HeuristicLipSyncAdapter(),
                renderer=FakeRenderBackend(),
                max_workers=max_workers,
            )

    def test_generates_missing_backgrounds_once_and_caches_on_rerender(
        self,
        tmp_path: Path,
    ) -> None:
        class RecordingImageGen(IImageGenStrategy):
            def __init__(self) -> None:
                self.calls: list[tuple[str, int, int, Path]] = []

            def generate_pose_sheet(
                self,
                prompt: str,
                *,
                poses: tuple[str, ...],
                output_dir: Path,
            ) -> CharacterRigManifest:
                raise NotImplementedError

            def generate_background(
                self,
                prompt: str,
                *,
                width: int = 2400,
                height: int = 1350,
                output_path: Path,
            ) -> Path:
                self.calls.append((prompt, width, height, output_path))
                output_path.parent.mkdir(parents=True, exist_ok=True)
                output_path.write_bytes(b"png")
                return output_path

        episode_ir = EpisodeIR(
            episode_id="ep-bg",
            title="BG Episode",
            style_pack_id="editorial-pop",
            acts=(
                ActIR(
                    act_number=1,
                    title="Act One",
                    scenes=(
                        SceneIR(
                            scene_id="sc1",
                            shots=(
                                ShotIR(
                                    shot_id="s1",
                                    duration_sec=2.0,
                                    background_id="night_market",
                                ),
                                ShotIR(
                                    shot_id="s2",
                                    duration_sec=2.0,
                                    background_id="night_market",
                                ),
                                ShotIR(
                                    shot_id="s3",
                                    duration_sec=1.0,
                                    background_id="../unsafe",
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        assets_dir = tmp_path / "assets"
        image_gen = RecordingImageGen()
        orchestrator = ParallelRenderOrchestrator(
            tts=SilentWavTTSAdapter(),
            lipsync=HeuristicLipSyncAdapter(),
            renderer=FakeRenderBackend(),
            image_gen=image_gen,
            assets_dir=assets_dir,
        )

        orchestrator.render_episode(
            _approved_context(episode_ir),
            work_dir=tmp_path / "work1",
            output_video_path=tmp_path / "ep1.mp4",
        )
        assert len(image_gen.calls) == 1
        prompt, width, height, out_path = image_gen.calls[0]
        assert "editorial-pop style" in prompt
        assert "night market" in prompt
        assert (width, height) == (1920, 1080)
        assert out_path == assets_dir / "night_market.png"
        assert out_path.is_file()

        orchestrator.render_episode(
            _approved_context(episode_ir),
            work_dir=tmp_path / "work2",
            output_video_path=tmp_path / "ep2.mp4",
        )
        assert len(image_gen.calls) == 1

        svg_assets = tmp_path / "svg_assets"
        svg_assets.mkdir()
        (svg_assets / "night_market.svg").write_text("<svg></svg>", encoding="utf-8")
        svg_gen = RecordingImageGen()
        ParallelRenderOrchestrator(
            tts=SilentWavTTSAdapter(),
            lipsync=HeuristicLipSyncAdapter(),
            renderer=FakeRenderBackend(),
            image_gen=svg_gen,
            assets_dir=svg_assets,
        ).render_episode(
            _approved_context(episode_ir),
            work_dir=tmp_path / "work3",
            output_video_path=tmp_path / "ep3.mp4",
        )
        assert svg_gen.calls == []

    def test_silent_shots_pad_master_audio_to_full_episode_duration(
        self,
        tmp_path: Path,
    ) -> None:
        episode_ir = EpisodeIR(
            episode_id="ep-pad",
            title="Pad Episode",
            style_pack_id="generic-pack",
            acts=(
                ActIR(
                    act_number=1,
                    title="Act One",
                    scenes=(
                        SceneIR(
                            scene_id="sc1",
                            shots=(
                                ShotIR(
                                    shot_id="silent-lead",
                                    duration_sec=2.0,
                                    background_id="bg1",
                                ),
                                ShotIR(
                                    shot_id="spoken",
                                    duration_sec=3.0,
                                    background_id="bg1",
                                    dialogue=(
                                        DialogueLineIR(
                                            speaker_id="narrator",
                                            text="hello",
                                            pose_id="hero",
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        )
        work_dir = tmp_path / "work"
        result = _orchestrator(FakeRenderBackend()).render_episode(
            _approved_context(episode_ir),
            work_dir=work_dir,
            output_video_path=tmp_path / "episode.mp4",
        )
        spoken_frames = _read_wav_frames(work_dir / "audio" / "sc1_spoken_0.wav")
        with wave.open(str(result.master_audio_path), "rb") as master_audio:
            assert master_audio.getnframes() == 120000
            frames = master_audio.readframes(120000)

        lead_silence = b"\x00\x00" * 48000
        assert frames[: len(lead_silence)] == lead_silence
        assert frames[len(lead_silence) : len(lead_silence) + len(spoken_frames)] == spoken_frames
