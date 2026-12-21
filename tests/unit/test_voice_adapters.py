"""Tests for hosted Gemini TTS and deterministic offline WAV synthesis."""
from __future__ import annotations

import base64
import json
import struct
import subprocess
import wave
from io import BytesIO
from pathlib import Path

import httpx
import pytest

from storyforge.domain.errors import ProviderAuthError, ProviderRateLimitError, StudioPluginError
from storyforge.infrastructure import voice_adapters
from storyforge.infrastructure.voice_adapters import (
    _PREBUILT_VOICES,
    EdgeTTSAdapter,
    GeminiTTSAdapter,
    SilentWavTTSAdapter,
    _resolve_edge_voice,
    _resolve_voice_name,
)


def _wav_bytes(*, sample_rate: int = 16000, frame_count: int = 8000) -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(struct.pack("<h", 0) * frame_count)
    return buffer.getvalue()


def _audio_response(audio_bytes: bytes) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "audio follows"},
                            {
                                "inlineData": {
                                    "mimeType": "audio/L16;codec=pcm;rate=24000",
                                    "data": base64.b64encode(audio_bytes).decode("ascii"),
                                }
                            },
                        ]
                    }
                }
            ]
        },
    )


def _adapter(response: httpx.Response, *, sample_rate: int = 24000) -> GeminiTTSAdapter:
    return GeminiTTSAdapter(
        api_key="test-key",
        sample_rate=sample_rate,
        client=httpx.Client(transport=httpx.MockTransport(lambda _request: response)),
    )


class TestGeminiTTSAdapter:
    def test_raw_pcm_is_wrapped_as_wav_and_request_is_exact(self, tmp_path: Path) -> None:
        requests: list[httpx.Request] = []
        pcm_bytes = struct.pack("<h", 0) * 4000

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _audio_response(pcm_bytes)

        adapter = GeminiTTSAdapter(
            api_key="test-key",
            sample_rate=8000,
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        output_path = tmp_path / "nested" / "dialogue.wav"
        result = adapter.synthesize_dialogue(
            "A line of dialogue",
            voice_id="generic-voice",
            output_path=output_path,
            emotion="hopeful",
        )

        assert result.audio_path == output_path
        assert result.duration_ms == 500
        assert result.sample_rate == 8000
        assert result.visemes == ()
        with wave.open(str(output_path), "rb") as wav_file:
            assert wav_file.getnchannels() == 1
            assert wav_file.getsampwidth() == 2
            assert wav_file.getframerate() == 8000
            assert wav_file.getnframes() == 4000
            assert wav_file.readframes(4000) == pcm_bytes

        assert len(requests) == 1
        request = requests[0]
        assert request.headers["x-goog-api-key"] == "test-key"
        assert request.headers["Content-Type"] == "application/json"
        assert request.url.path.endswith(
            "/models/gemini-3.8-flash-tts:generateContent"
        )
        payload = json.loads(request.content)
        assert payload == {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": "A line of dialogue"}],
                }
            ],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {
                            "voiceName": _resolve_voice_name("generic-voice")
                        }
                    }
                },
            },
        }

    def test_pre_wrapped_riff_wav_is_written_without_modification(
        self,
        tmp_path: Path,
    ) -> None:
        wav_bytes = _wav_bytes(sample_rate=16000, frame_count=8000)
        adapter = _adapter(_audio_response(wav_bytes))
        output_path = tmp_path / "dialogue.wav"

        result = adapter.synthesize_dialogue(
            "Dialogue",
            voice_id="generic-voice",
            output_path=output_path,
        )

        assert output_path.read_bytes() == wav_bytes
        assert result.duration_ms == 500
        assert result.sample_rate == 16000

    @pytest.mark.parametrize("api_key", [None, "", "   "])
    def test_missing_or_blank_api_key_raises_auth_error(
        self,
        api_key: str | None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ProviderAuthError) as exc_info:
            GeminiTTSAdapter(api_key=api_key)
        assert exc_info.value.provider == "gemini_tts"

    @pytest.mark.parametrize("sample_rate", [0, -24000])
    def test_invalid_sample_rate_is_rejected(self, sample_rate: int) -> None:
        with pytest.raises(ValueError, match="sample_rate must be positive"):
            GeminiTTSAdapter(api_key="test-key", sample_rate=sample_rate)

    def test_api_key_can_come_from_custom_environment_variable(
        self,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        monkeypatch.setenv("TEST_TTS_KEY", "environment-key")
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _audio_response(_wav_bytes())

        adapter = GeminiTTSAdapter(
            env_var="TEST_TTS_KEY",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        adapter.synthesize_dialogue(
            "Dialogue",
            voice_id="generic-voice",
            output_path=tmp_path / "dialogue.wav",
        )
        assert requests[0].headers["x-goog-api-key"] == "environment-key"

    @pytest.mark.parametrize("status_code", [401, 403])
    def test_auth_http_errors(self, status_code: int, tmp_path: Path) -> None:
        adapter = _adapter(httpx.Response(status_code, text="denied"))
        with pytest.raises(ProviderAuthError) as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize("status_code", [429, 500, 599])
    def test_rate_limit_and_server_errors(self, status_code: int, tmp_path: Path) -> None:
        adapter = _adapter(httpx.Response(status_code, text="unavailable"))
        with pytest.raises(ProviderRateLimitError) as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is True

    def test_other_http_error_is_retryable(self, tmp_path: Path) -> None:
        adapter = _adapter(httpx.Response(400, text="bad request"))
        with pytest.raises(StudioPluginError) as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is True

    def test_network_error_is_retryable(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        adapter = GeminiTTSAdapter(
            api_key="test-key",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )
        with pytest.raises(StudioPluginError) as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is True

    def test_missing_audio_data_is_non_retryable(self, tmp_path: Path) -> None:
        response = httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "no audio"}]}}]},
        )
        adapter = _adapter(response)
        with pytest.raises(StudioPluginError, match=r"inlineData\.data") as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize(
        "response_body",
        [
            [],
            {},
            {"candidates": [None]},
            {"candidates": [{"content": None}]},
            {"candidates": [{"content": {"parts": None}}]},
            {"candidates": [{"content": {"parts": [{"inlineData": {"data": "%%%"}}]}}]},
            {"candidates": [{"content": {"parts": [{"inlineData": {"data": ""}}]}}]},
        ],
    )
    def test_malformed_audio_payloads_are_non_retryable(
        self,
        response_body: object,
        tmp_path: Path,
    ) -> None:
        adapter = _adapter(httpx.Response(200, json=response_body))
        with pytest.raises(StudioPluginError) as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is False

    def test_invalid_json_is_non_retryable(self, tmp_path: Path) -> None:
        adapter = _adapter(httpx.Response(200, text="not-json"))
        with pytest.raises(StudioPluginError) as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is False

    def test_blank_dialogue_is_rejected(self, tmp_path: Path) -> None:
        adapter = _adapter(_audio_response(_wav_bytes()))
        with pytest.raises(ValueError, match="Dialogue text cannot be empty"):
            adapter.synthesize_dialogue(
                "  \n",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )

    def test_invalid_riff_audio_is_non_retryable(self, tmp_path: Path) -> None:
        adapter = _adapter(_audio_response(b"RIFF-not-a-wave"))
        with pytest.raises(StudioPluginError, match="valid WAV") as exc_info:
            adapter.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )
        assert exc_info.value.retryable is False

    def test_resolve_voice_name_canonical_and_deterministic(self) -> None:
        assert _resolve_voice_name("kore") == "Kore"
        assert _resolve_voice_name("  PUCK ") == "Puck"
        assert _resolve_voice_name("Zephyr") == "Zephyr"

        first = _resolve_voice_name("meera")
        second = _resolve_voice_name("  MEERA  ")
        assert first in _PREBUILT_VOICES
        assert first == second

    def test_context_manager_closes_only_owned_client(self, tmp_path: Path) -> None:
        external_client = httpx.Client(
            transport=httpx.MockTransport(lambda _request: _audio_response(_wav_bytes()))
        )
        with GeminiTTSAdapter(api_key="test-key", client=external_client):
            pass
        assert not external_client.is_closed
        external_client.close()

        owned = GeminiTTSAdapter(api_key="test-key")
        with owned as entered:
            assert entered is owned
        assert owned._client is None
        with pytest.raises(StudioPluginError, match="client is closed"):
            owned.synthesize_dialogue(
                "Dialogue",
                voice_id="generic-voice",
                output_path=tmp_path / "dialogue.wav",
            )


class TestSilentWavTTSAdapter:
    @pytest.mark.parametrize(
        ("text", "expected_duration_ms", "expected_frames"),
        [("short", 500, 12000), ("  ten chars!  ", 550, 13200)],
    )
    def test_writes_real_wav_with_exact_duration(
        self,
        text: str,
        expected_duration_ms: int,
        expected_frames: int,
        tmp_path: Path,
    ) -> None:
        output_path = tmp_path / "nested" / f"dialogue-{expected_duration_ms}.wav"
        result = SilentWavTTSAdapter().synthesize_dialogue(
            text,
            voice_id="unused-offline-voice",
            output_path=output_path,
        )

        assert result.audio_path == output_path
        assert result.duration_ms == expected_duration_ms
        assert result.sample_rate == 24000
        assert result.visemes == ()
        with wave.open(str(output_path), "rb") as wav_file:
            assert wav_file.getnchannels() == 1
            assert wav_file.getsampwidth() == 2
            assert wav_file.getframerate() == 24000
            assert wav_file.getnframes() == expected_frames
            frames = wav_file.readframes(expected_frames)
            assert len(frames) == expected_frames * 2
            assert any(frames)

    def test_output_is_deterministic(self, tmp_path: Path) -> None:
        adapter = SilentWavTTSAdapter()
        first = adapter.synthesize_dialogue(
            "Same dialogue",
            voice_id="offline",
            output_path=tmp_path / "first.wav",
        )
        second = adapter.synthesize_dialogue(
            "Same dialogue",
            voice_id="offline",
            output_path=tmp_path / "second.wav",
        )
        assert first.audio_path.read_bytes() == second.audio_path.read_bytes()

    def test_blank_dialogue_is_rejected(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="Dialogue text cannot be empty"):
            SilentWavTTSAdapter().synthesize_dialogue(
                " \t ",
                voice_id="offline",
                output_path=tmp_path / "dialogue.wav",
            )

    @pytest.mark.parametrize(
        "options",
        [
            {"sample_rate": 0},
            {"sample_rate": -24000},
            {"min_duration_ms": 0},
            {"ms_per_char": -1},
        ],
    )
    def test_invalid_timing_configuration_is_rejected(
        self,
        options: dict[str, int],
    ) -> None:
        with pytest.raises(ValueError):
            SilentWavTTSAdapter(**options)


class TestEdgeTTSAdapter:
    def test_resolve_edge_voice_passthrough_and_deterministic_hash(self) -> None:
        assert _resolve_edge_voice("hi-IN-SwaraNeural") == "hi-IN-SwaraNeural"
        assert _resolve_edge_voice("  en-US-AriaNeural ") == "en-US-AriaNeural"
        first = _resolve_edge_voice("meera")
        second = _resolve_edge_voice("  MEERA ")
        assert first in EdgeTTSAdapter._DEFAULT_VOICES
        assert first == second

    def test_synthesizes_mp3_converts_to_wav_and_cleans_temp_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        captured: dict[str, object] = {}

        class _FakeCommunicate:
            def __init__(self, text: str, voice: str) -> None:
                captured["text"] = text
                captured["voice"] = voice

            def save_sync(self, audio_fname: str) -> None:
                mp3_path = Path(audio_fname)
                captured["tmp_mp3"] = mp3_path
                mp3_path.write_bytes(b"fake-mp3")

        def fake_run(command: list[str], **_kwargs: object) -> subprocess.CompletedProcess[str]:
            captured["command"] = command
            out_path = Path(command[-1])
            out_path.write_bytes(_wav_bytes(sample_rate=24000, frame_count=12000))
            return subprocess.CompletedProcess(command, 0, stdout="", stderr="")

        monkeypatch.setattr(voice_adapters.edge_tts, "Communicate", _FakeCommunicate)
        monkeypatch.setattr(voice_adapters.subprocess, "run", fake_run)

        output_path = tmp_path / "audio" / "line.wav"
        result = EdgeTTSAdapter().synthesize_dialogue(
            "Hello world",
            voice_id="hi-IN-MadhurNeural",
            output_path=output_path,
        )

        assert captured["text"] == "Hello world"
        assert captured["voice"] == "hi-IN-MadhurNeural"
        assert captured["command"] == [
            "ffmpeg",
            "-y",
            "-i",
            str(captured["tmp_mp3"]),
            "-ac",
            "1",
            "-ar",
            "24000",
            "-sample_fmt",
            "s16",
            str(output_path),
        ]
        assert not Path(str(captured["tmp_mp3"])).exists()
        assert result.audio_path == output_path
        assert result.duration_ms == 500
        assert result.sample_rate == 24000
        assert result.visemes == ()

    def test_wraps_edge_tts_and_ffmpeg_failures_and_cleans_temp_file(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        temp_paths: list[Path] = []

        class _FailingCommunicate:
            def __init__(self, text: str, voice: str) -> None:
                pass

            def save_sync(self, audio_fname: str) -> None:
                temp_paths.append(Path(audio_fname))
                raise RuntimeError("socket timeout")

        monkeypatch.setattr(voice_adapters.edge_tts, "Communicate", _FailingCommunicate)
        with pytest.raises(StudioPluginError, match="socket timeout") as exc_info:
            EdgeTTSAdapter().synthesize_dialogue(
                "Hello",
                voice_id="meera",
                output_path=tmp_path / "err1.wav",
            )
        assert exc_info.value.provider == "edge_tts"
        assert not temp_paths[-1].exists()

        class _OkCommunicate:
            def __init__(self, text: str, voice: str) -> None:
                pass

            def save_sync(self, audio_fname: str) -> None:
                path = Path(audio_fname)
                temp_paths.append(path)
                path.write_bytes(b"mp3")

        def failing_ffmpeg(
            command: list[str], **_kwargs: object
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(command, 1, stdout="", stderr="bad codec")

        monkeypatch.setattr(voice_adapters.edge_tts, "Communicate", _OkCommunicate)
        monkeypatch.setattr(voice_adapters.subprocess, "run", failing_ffmpeg)
        with pytest.raises(StudioPluginError, match="bad codec") as exc_ff:
            EdgeTTSAdapter().synthesize_dialogue(
                "Hello",
                voice_id="meera",
                output_path=tmp_path / "err2.wav",
            )
        assert exc_ff.value.provider == "edge_tts"
        assert not temp_paths[-1].exists()

    def test_rejects_blank_dialogue_and_invalid_sample_rate(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="sample_rate must be positive"):
            EdgeTTSAdapter(sample_rate=0)
        with pytest.raises(ValueError, match="Dialogue text cannot be empty"):
            EdgeTTSAdapter().synthesize_dialogue(
                "  ",
                voice_id="meera",
                output_path=tmp_path / "blank.wav",
            )
