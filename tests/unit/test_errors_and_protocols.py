"""Tests for domain errors and protocols."""
from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from storyforge.domain.errors import (
    AssetValidationError,
    InvalidStateTransitionError,
    ProviderAuthError,
    ProviderRateLimitError,
    RenderBackendError,
    StudioPluginError,
)
from storyforge.domain.protocols import (
    CharacterRigManifest,
    IImageGenStrategy,
    ILipSyncEngine,
    ILLMProvider,
    IRenderBackend,
    ITTSProvider,
    IVoiceCloner,
    RenderChunkResult,
    SynthesizedAudio,
    VisemeCue,
    VoiceProfile,
)


class TestStudioPluginError:
    """Test base StudioPluginError and subclasses."""

    def test_base_error_attributes(self) -> None:
        err = StudioPluginError("test message", "test_provider", True, {"key": "value"})
        assert err.message == "test message"
        assert err.provider == "test_provider"
        assert err.retryable is True
        assert err.details == {"key": "value"}

    def test_base_error_default_details(self) -> None:
        err = StudioPluginError("test", "provider")
        assert err.details == {}

    def test_base_error_immutable_details(self) -> None:
        details = {"key": "value"}
        err = StudioPluginError("test", "provider", details=details)
        details["key"] = "modified"
        assert err.details == {"key": "value"}

    def test_provider_rate_limit_error_retryable_default(self) -> None:
        err = ProviderRateLimitError("rate limited", "gemini")
        assert err.retryable is True

    def test_provider_auth_error_retryable_default(self) -> None:
        err = ProviderAuthError("auth failed", "gemini")
        assert err.retryable is False

    def test_asset_validation_error_retryable_default(self) -> None:
        err = AssetValidationError("invalid asset", "renderer")
        assert err.retryable is False

    def test_render_backend_error_retryable_default(self) -> None:
        err = RenderBackendError("render failed", "ffmpeg")
        assert err.retryable is False

    def test_invalid_state_transition_error_retryable_default(self) -> None:
        err = InvalidStateTransitionError("bad transition", "engine")
        assert err.retryable is False

    def test_lsp_hierarchy(self) -> None:
        errors = [
            ProviderRateLimitError("x", "p"),
            ProviderAuthError("x", "p"),
            AssetValidationError("x", "p"),
            RenderBackendError("x", "p"),
            InvalidStateTransitionError("x", "p"),
        ]
        for err in errors:
            assert isinstance(err, StudioPluginError)
            assert isinstance(err, Exception)

    def test_string_representation(self) -> None:
        err = ProviderRateLimitError("rate limited", "gemini", {"retry_after": 60})
        assert "rate limited" in str(err)
        assert "gemini" in str(err)


class DummyLLMProvider:
    def format_story_to_script(self, raw_story: str, *, target_minutes: int = 15) -> str:
        return raw_story[:target_minutes]

    def compile_script_to_ir(
        self, approved_script: str, *, style_pack_id: str
    ) -> dict[str, object]:
        return {"script": approved_script, "style": style_pack_id}


class DummyImageGenStrategy:
    def generate_pose_sheet(
        self,
        prompt: str,
        *,
        poses: tuple[str, ...],
        output_dir: Path,
    ) -> CharacterRigManifest:
        return CharacterRigManifest(
            character_id="test",
            pose_paths={p: output_dir / f"{p}.png" for p in poses},
            metadata={},
        )

    def generate_background(
        self,
        prompt: str,
        *,
        width: int = 2400,
        height: int = 1350,
        output_path: Path,
    ) -> Path:
        return output_path


class DummyTTSProvider:
    def synthesize_dialogue(
        self,
        text: str,
        *,
        voice_id: str,
        output_path: Path,
        emotion: str = "neutral",
    ) -> SynthesizedAudio:
        return SynthesizedAudio(
            audio_path=output_path,
            duration_ms=1000,
            sample_rate=22050,
            visemes=(),
        )


class DummyVoiceCloner:
    def clone_voice_profile(
        self,
        sample_paths: tuple[Path, ...],
        *,
        profile_name: str,
    ) -> VoiceProfile:
        return VoiceProfile(
            profile_name=profile_name,
            sample_paths=sample_paths,
            pitch_semitones=0.0,
            eq_profile={},
        )

    def tweak_voice_pitch_eq(
        self,
        input_audio: Path,
        *,
        semitones: float,
        output_path: Path,
    ) -> Path:
        return output_path


class DummyLipSyncEngine:
    def extract_visemes(
        self,
        audio_path: Path,
        *,
        language: str = "hi-en",
    ) -> tuple[VisemeCue, ...]:
        return (
            VisemeCue(phoneme="a", start_ms=0, end_ms=100, mouth_shape="open"),
        )


class DummyRenderBackend:
    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        return RenderChunkResult(
            chunk_path=output_path,
            duration_ms=5000,
            frame_count=150,
            metadata={},
        )

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        return output_path


class TestProtocolsRuntimeCheckable:
    """Test @runtime_checkable Protocol compliance."""

    def test_illm_provider(self) -> None:
        provider = DummyLLMProvider()
        assert isinstance(provider, ILLMProvider)

    def test_iimage_gen_strategy(self) -> None:
        strategy = DummyImageGenStrategy()
        assert isinstance(strategy, IImageGenStrategy)

    def test_itts_provider(self) -> None:
        provider = DummyTTSProvider()
        assert isinstance(provider, ITTSProvider)

    def test_ivoice_cloner(self) -> None:
        cloner = DummyVoiceCloner()
        assert isinstance(cloner, IVoiceCloner)

    def test_ilip_sync_engine(self) -> None:
        engine = DummyLipSyncEngine()
        assert isinstance(engine, ILipSyncEngine)

    def test_irender_backend(self) -> None:
        backend = DummyRenderBackend()
        assert isinstance(backend, IRenderBackend)


class TestFrozenDataclasses:
    """Test frozen dataclass immutability."""

    def test_viseme_cue_immutable(self) -> None:
        cue = VisemeCue(phoneme="a", start_ms=0, end_ms=100, mouth_shape="open")
        with pytest.raises(FrozenInstanceError):
            cue.phoneme = "b"

    def test_synthesized_audio_immutable(self) -> None:
        audio = SynthesizedAudio(
            audio_path=Path("test.wav"),
            duration_ms=1000,
            sample_rate=22050,
            visemes=(),
        )
        with pytest.raises(FrozenInstanceError):
            audio.duration_ms = 2000

    def test_voice_profile_immutable(self) -> None:
        profile = VoiceProfile(
            profile_name="test",
            sample_paths=(Path("a.wav"),),
            pitch_semitones=0.0,
            eq_profile={},
        )
        with pytest.raises(FrozenInstanceError):
            profile.pitch_semitones = 1.0

    def test_character_rig_manifest_immutable(self) -> None:
        manifest = CharacterRigManifest(
            character_id="test",
            pose_paths={},
            metadata={},
        )
        with pytest.raises(FrozenInstanceError):
            manifest.character_id = "other"

    def test_render_chunk_result_immutable(self) -> None:
        result = RenderChunkResult(
            chunk_path=Path("out.mp4"),
            duration_ms=1000,
            frame_count=30,
            metadata={},
        )
        with pytest.raises(FrozenInstanceError):
            result.duration_ms = 2000