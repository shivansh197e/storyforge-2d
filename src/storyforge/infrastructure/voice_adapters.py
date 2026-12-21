"""Speech synthesis adapters for hosted Gemini TTS and offline WAV output."""
from __future__ import annotations

import base64
import binascii
import hashlib
import math
import os
import struct
import wave
from pathlib import Path
from typing import Any

import httpx

from storyforge.domain.errors import ProviderAuthError, ProviderRateLimitError, StudioPluginError
from storyforge.domain.protocols import ITTSProvider, SynthesizedAudio

_PREBUILT_VOICES: tuple[str, ...] = (
    "Kore",
    "Puck",
    "Zephyr",
    "Charon",
    "Aoede",
    "Fenrir",
    "Leda",
    "Orus",
    "Callirrhoe",
    "Autonoe",
    "Enceladus",
    "Iapetus",
    "Umbriel",
    "Algieba",
    "Despina",
    "Erinome",
    "Algenib",
    "Rasalgethi",
    "Laomedeia",
    "Achernar",
    "Alnilam",
    "Schedar",
    "Gacrux",
    "Pulcherrima",
    "Achird",
    "Zubenelgenubi",
    "Vindemiatrix",
    "Sadachbia",
    "Sadaltager",
    "Sulafat",
)
_PREBUILT_VOICE_MAP = {voice.lower(): voice for voice in _PREBUILT_VOICES}


def _resolve_voice_name(voice_id: str) -> str:
    """Resolve a speaker ID to a canonical Gemini TTS prebuilt voice name."""
    normalized = voice_id.strip().lower()
    if normalized in _PREBUILT_VOICE_MAP:
        return _PREBUILT_VOICE_MAP[normalized]
    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
    return _PREBUILT_VOICES[int.from_bytes(digest, "big") % len(_PREBUILT_VOICES)]


class GeminiTTSAdapter(ITTSProvider):
    """Synthesize dialogue through Gemini's generateContent audio API."""

    _PROVIDER = "gemini_tts"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "gemini-3.8-flash-tts",
        env_var: str = "GEMINI_API_KEY",
        sample_rate: int = 24000,
        client: httpx.Client | None = None,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        resolved_key = api_key or os.getenv(env_var) or ""
        if not resolved_key.strip():
            raise ProviderAuthError(
                f"API key not provided for Gemini TTS. Set {env_var} or pass api_key.",
                provider=self._PROVIDER,
            )
        self._api_key = resolved_key
        self._sample_rate = sample_rate
        self._base_url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        self._owns_client = client is None
        self._client: httpx.Client | None = client or httpx.Client(timeout=60.0)

    def synthesize_dialogue(
        self,
        text: str,
        *,
        voice_id: str,
        output_path: Path,
        emotion: str = "neutral",
    ) -> SynthesizedAudio:
        """Synthesize dialogue and persist a readable mono WAV file."""
        if not text.strip():
            raise ValueError("Dialogue text cannot be empty")
        payload: dict[str, Any] = {
            "contents": [
                {"role": "user", "parts": [{"text": text}]}
            ],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {
                        "prebuiltVoiceConfig": {"voiceName": _resolve_voice_name(voice_id)}
                    }
                },
            },
        }
        audio_bytes = self._extract_audio_bytes(self._make_request(payload))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if audio_bytes.startswith(b"RIFF"):
            output_path.write_bytes(audio_bytes)
        else:
            self._write_pcm_wav(audio_bytes, output_path)
        duration_ms, sample_rate = self._read_wav_metadata(output_path)
        return SynthesizedAudio(
            audio_path=output_path,
            duration_ms=duration_ms,
            sample_rate=sample_rate,
            visemes=(),
        )

    def _make_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        client = self._client
        if client is None:
            raise StudioPluginError(
                "Gemini TTS HTTP client is closed.",
                provider=self._PROVIDER,
                retryable=False,
            )
        try:
            response = client.post(
                self._base_url,
                json=payload,
                headers={
                    "x-goog-api-key": self._api_key,
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            data: object = response.json()
        except httpx.HTTPStatusError as err:
            raise self._http_error(err) from err
        except httpx.HTTPError as err:
            raise StudioPluginError(
                f"Gemini TTS network error: {err}",
                provider=self._PROVIDER,
                retryable=True,
            ) from err
        except ValueError as err:
            raise self._malformed_response("Invalid JSON in Gemini TTS response.") from err
        if not isinstance(data, dict):
            raise self._malformed_response("Gemini TTS response must be a JSON object.")
        return data

    def _http_error(self, error: httpx.HTTPStatusError) -> StudioPluginError:
        status = error.response.status_code
        if status in (401, 403):
            return ProviderAuthError(
                f"Gemini TTS authentication failed: {error.response.text}",
                provider=self._PROVIDER,
            )
        if status == 429 or 500 <= status <= 599:
            return ProviderRateLimitError(
                f"Gemini TTS rate limit or server error: {error.response.text}",
                provider=self._PROVIDER,
            )
        return StudioPluginError(
            f"Gemini TTS HTTP error {status}: {error.response.text}",
            provider=self._PROVIDER,
            retryable=True,
        )

    def _extract_audio_bytes(self, response: dict[str, Any]) -> bytes:
        for part in self._response_parts(response):
            inline_data = part.get("inlineData")
            if not isinstance(inline_data, dict):
                continue
            encoded = inline_data.get("data")
            if not isinstance(encoded, str) or not encoded:
                continue
            try:
                decoded = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as err:
                raise self._malformed_response("inlineData.data is not valid base64.") from err
            if decoded:
                return decoded
        raise self._malformed_response(
            "Gemini TTS response did not contain audio inlineData.data."
        )

    def _response_parts(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        candidates = response.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise self._malformed_response("Gemini TTS response has no candidates.")
        first_candidate = candidates[0]
        if not isinstance(first_candidate, dict):
            raise self._malformed_response("Gemini TTS candidate must be an object.")
        content = first_candidate.get("content")
        if not isinstance(content, dict):
            raise self._malformed_response("Gemini TTS candidate has no content object.")
        parts = content.get("parts")
        if not isinstance(parts, list):
            raise self._malformed_response("Gemini TTS content has no parts list.")
        return [part for part in parts if isinstance(part, dict)]

    def _write_pcm_wav(self, audio_bytes: bytes, output_path: Path) -> None:
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self._sample_rate)
            wav_file.writeframes(audio_bytes)

    def _read_wav_metadata(self, output_path: Path) -> tuple[int, int]:
        try:
            with wave.open(str(output_path), "rb") as wav_file:
                frame_count = wav_file.getnframes()
                sample_rate = wav_file.getframerate()
            duration_ms = round(frame_count / sample_rate * 1000)
        except (OSError, EOFError, wave.Error, ZeroDivisionError) as err:
            raise self._malformed_response("Generated audio is not a valid WAV file.") from err
        return duration_ms, sample_rate

    def _malformed_response(self, message: str) -> StudioPluginError:
        return StudioPluginError(message, provider=self._PROVIDER, retryable=False)

    def close(self) -> None:
        """Close the HTTP client only when this adapter owns it."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> GeminiTTSAdapter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object | None,
    ) -> None:
        self.close()


class SilentWavTTSAdapter(ITTSProvider):
    """Deterministic offline TTS substitute that writes quiet PCM WAV files."""

    _TONE_FREQUENCY_HZ = 220
    _TONE_AMPLITUDE = 200

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        ms_per_char: int = 55,
        min_duration_ms: int = 500,
    ) -> None:
        if sample_rate <= 0:
            raise ValueError("sample_rate must be positive")
        if min_duration_ms <= 0:
            raise ValueError("min_duration_ms must be positive")
        if ms_per_char < 0:
            raise ValueError("ms_per_char cannot be negative")
        self._sample_rate = sample_rate
        self._ms_per_char = ms_per_char
        self._min_duration_ms = min_duration_ms

    def synthesize_dialogue(
        self,
        text: str,
        *,
        voice_id: str,
        output_path: Path,
        emotion: str = "neutral",
    ) -> SynthesizedAudio:
        """Write a quiet sine tone derived from stripped text length."""
        stripped_text = text.strip()
        if not stripped_text:
            raise ValueError("Dialogue text cannot be empty")
        duration_ms = max(self._min_duration_ms, len(stripped_text) * self._ms_per_char)
        frame_count = round(self._sample_rate * duration_ms / 1000)
        frames = b"".join(
            struct.pack(
                "<h",
                round(
                    self._TONE_AMPLITUDE
                    * math.sin(
                        2 * math.pi * self._TONE_FREQUENCY_HZ * frame_index / self._sample_rate
                    )
                ),
            )
            for frame_index in range(frame_count)
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with wave.open(str(output_path), "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self._sample_rate)
            wav_file.writeframes(frames)
        return SynthesizedAudio(
            audio_path=output_path,
            duration_ms=duration_ms,
            sample_rate=self._sample_rate,
            visemes=(),
        )
