"""Lip-sync adapters for Rhubarb CLI and deterministic offline cue generation."""
from __future__ import annotations

import json
import math
import subprocess
import wave
from collections.abc import Callable
from pathlib import Path
from typing import TypeGuard

from storyforge.domain.errors import StudioPluginError
from storyforge.domain.protocols import ILipSyncEngine, VisemeCue


class RhubarbLipSyncAdapter(ILipSyncEngine):
    """Extract phonetic mouth cues by invoking the Rhubarb executable."""

    _PROVIDER = "rhubarb"
    _MOUTH_SHAPES = frozenset("ABCDEFGHX")

    def __init__(
        self,
        *,
        executable: str = "rhubarb",
        runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
    ) -> None:
        self._executable = executable
        self._runner = runner

    def extract_visemes(
        self,
        audio_path: Path,
        *,
        language: str = "hi-en",
    ) -> tuple[VisemeCue, ...]:
        """Run Rhubarb and convert its JSON mouth cues to millisecond timings."""
        if not audio_path.is_file():
            raise StudioPluginError(
                f"Audio file not found: {audio_path}",
                provider=self._PROVIDER,
                retryable=False,
            )
        command = [self._executable, "-r", "phonetic", "-f", "json", str(audio_path)]
        runner = self._runner or subprocess.run
        try:
            completed = runner(command, capture_output=True, text=True, check=False)
        except FileNotFoundError as err:
            raise StudioPluginError(
                f"Rhubarb executable not found: {self._executable}",
                provider=self._PROVIDER,
                retryable=False,
            ) from err
        if completed.returncode != 0:
            raise StudioPluginError(
                f"Rhubarb failed with exit code {completed.returncode}: {completed.stderr}",
                provider=self._PROVIDER,
                retryable=False,
            )
        return self._parse_mouth_cues(completed.stdout)

    def _parse_mouth_cues(self, stdout: str) -> tuple[VisemeCue, ...]:
        try:
            data: object = json.loads(stdout)
        except json.JSONDecodeError as err:
            raise self._invalid_output("Rhubarb returned invalid JSON.") from err
        if not isinstance(data, dict) or not isinstance(data.get("mouthCues"), list):
            raise self._invalid_output("Rhubarb JSON is missing the mouthCues list.")
        mouth_cues = data["mouthCues"]
        return tuple(self._parse_cue(cue) for cue in mouth_cues)

    def _parse_cue(self, cue: object) -> VisemeCue:
        if not isinstance(cue, dict):
            raise self._invalid_output("Each Rhubarb mouth cue must be an object.")
        start = cue.get("start")
        end = cue.get("end")
        value = cue.get("value")
        if not self._is_number(start) or not self._is_number(end):
            raise self._invalid_output("Rhubarb mouth cue timings must be numbers.")
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end):
            raise self._invalid_output("Rhubarb mouth cue timings must be finite and ordered.")
        if not isinstance(value, str) or value not in self._MOUTH_SHAPES:
            raise self._invalid_output("Rhubarb mouth cue has an invalid value.")
        return VisemeCue(
            phoneme=value,
            start_ms=round(start * 1000),
            end_ms=round(end * 1000),
            mouth_shape=value,
        )

    @staticmethod
    def _is_number(value: object) -> TypeGuard[int | float]:
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    def _invalid_output(self, message: str) -> StudioPluginError:
        return StudioPluginError(message, provider=self._PROVIDER, retryable=False)


class HeuristicLipSyncAdapter(ILipSyncEngine):
    """Generate deterministic visemes from WAV duration without native binaries."""

    _PROVIDER = "heuristic"
    _CUE_DURATION_MS = 120
    _MOUTH_SHAPES = ("X", "A", "B", "C", "D", "E", "F", "X")

    def extract_visemes(
        self,
        audio_path: Path,
        *,
        language: str = "hi-en",
    ) -> tuple[VisemeCue, ...]:
        """Cover the complete WAV duration with contiguous 120 ms cues."""
        if not audio_path.is_file():
            raise StudioPluginError(
                f"Audio file not found: {audio_path}",
                provider=self._PROVIDER,
                retryable=False,
            )
        try:
            with wave.open(str(audio_path), "rb") as wav_file:
                frame_count = wav_file.getnframes()
                sample_rate = wav_file.getframerate()
            duration_ms = round(frame_count / sample_rate * 1000)
        except (OSError, EOFError, wave.Error, ZeroDivisionError) as err:
            raise StudioPluginError(
                f"Invalid WAV audio file: {audio_path}",
                provider=self._PROVIDER,
                retryable=False,
            ) from err

        cues: list[VisemeCue] = []
        for index, start_ms in enumerate(range(0, duration_ms, self._CUE_DURATION_MS)):
            shape = self._MOUTH_SHAPES[index % len(self._MOUTH_SHAPES)]
            cues.append(
                VisemeCue(
                    phoneme=shape,
                    start_ms=start_ms,
                    end_ms=min(start_ms + self._CUE_DURATION_MS, duration_ms),
                    mouth_shape=shape,
                )
            )
        return tuple(cues)
