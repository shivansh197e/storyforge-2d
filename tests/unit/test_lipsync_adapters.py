"""Tests for Rhubarb CLI and deterministic heuristic lip-sync adapters."""
from __future__ import annotations

import json
import subprocess
from itertools import pairwise
from pathlib import Path

import pytest

from storyforge.domain.errors import StudioPluginError
from storyforge.domain.protocols import VisemeCue
from storyforge.infrastructure.lipsync_adapters import (
    HeuristicLipSyncAdapter,
    RhubarbLipSyncAdapter,
)
from storyforge.infrastructure.voice_adapters import SilentWavTTSAdapter


def _completed(
    command: list[str],
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr=stderr)


class TestRhubarbLipSyncAdapter:
    def test_invokes_phonetic_json_mode_and_parses_exact_cues(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "dialogue.wav"
        audio_path.write_bytes(b"test-audio")
        calls: list[tuple[list[str], dict[str, object]]] = []
        response = {
            "mouthCues": [
                {"start": 0.0, "end": 0.1254, "value": "X"},
                {"start": 0.1254, "end": 0.5, "value": "A"},
                {"start": 0.5, "end": 1.0, "value": "H"},
            ]
        }

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            calls.append((command, kwargs))
            return _completed(command, stdout=json.dumps(response))

        result = RhubarbLipSyncAdapter(runner=fake_runner).extract_visemes(audio_path)

        assert result == (
            VisemeCue(phoneme="X", start_ms=0, end_ms=125, mouth_shape="X"),
            VisemeCue(phoneme="A", start_ms=125, end_ms=500, mouth_shape="A"),
            VisemeCue(phoneme="H", start_ms=500, end_ms=1000, mouth_shape="H"),
        )
        assert calls == [
            (
                ["rhubarb", "-r", "phonetic", "-f", "json", str(audio_path)],
                {"capture_output": True, "text": True, "check": False},
            )
        ]

    def test_custom_executable_is_used(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "dialogue.wav"
        audio_path.write_bytes(b"test-audio")
        commands: list[list[str]] = []

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            commands.append(command)
            return _completed(command, stdout='{"mouthCues": []}')

        result = RhubarbLipSyncAdapter(
            executable="generic-rhubarb-binary",
            runner=fake_runner,
        ).extract_visemes(audio_path, language="en")

        assert result == ()
        assert commands[0][0] == "generic-rhubarb-binary"

    def test_missing_audio_file_is_non_retryable(self, tmp_path: Path) -> None:
        with pytest.raises(StudioPluginError, match="Audio file not found") as exc_info:
            RhubarbLipSyncAdapter().extract_visemes(tmp_path / "missing.wav")
        assert exc_info.value.provider == "rhubarb"
        assert exc_info.value.retryable is False

    def test_missing_binary_is_non_retryable(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "dialogue.wav"
        audio_path.write_bytes(b"test-audio")

        def missing_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError(command[0])

        with pytest.raises(StudioPluginError, match="executable not found") as exc_info:
            RhubarbLipSyncAdapter(runner=missing_runner).extract_visemes(audio_path)
        assert exc_info.value.retryable is False

    def test_nonzero_exit_is_non_retryable(self, tmp_path: Path) -> None:
        audio_path = tmp_path / "dialogue.wav"
        audio_path.write_bytes(b"test-audio")

        def failed_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            return _completed(command, returncode=2, stderr="unsupported audio")

        with pytest.raises(StudioPluginError, match="exit code 2") as exc_info:
            RhubarbLipSyncAdapter(runner=failed_runner).extract_visemes(audio_path)
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize("stdout", ["not-json", "{}", '{"mouthCues": {}}', "[]"])
    def test_invalid_json_or_missing_mouth_cues(
        self,
        stdout: str,
        tmp_path: Path,
    ) -> None:
        audio_path = tmp_path / "dialogue.wav"
        audio_path.write_bytes(b"test-audio")

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            return _completed(command, stdout=stdout)

        with pytest.raises(StudioPluginError) as exc_info:
            RhubarbLipSyncAdapter(runner=fake_runner).extract_visemes(audio_path)
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize(
        "cue",
        [
            None,
            {"start": "zero", "end": 1.0, "value": "A"},
            {"start": 0.0, "end": False, "value": "A"},
            {"start": 0.0, "end": 1.0, "value": "invalid"},
        ],
    )
    def test_malformed_individual_cues_are_non_retryable(
        self,
        cue: object,
        tmp_path: Path,
    ) -> None:
        audio_path = tmp_path / "dialogue.wav"
        audio_path.write_bytes(b"test-audio")

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            return _completed(command, stdout=json.dumps({"mouthCues": [cue]}))

        with pytest.raises(StudioPluginError) as exc_info:
            RhubarbLipSyncAdapter(runner=fake_runner).extract_visemes(audio_path)
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize(
        "cue",
        [
            {"start": float("nan"), "end": 1.0, "value": "A"},
            {"start": 0.5, "end": 0.25, "value": "A"},
        ],
    )
    def test_non_finite_or_reversed_cue_timings_are_rejected(
        self,
        cue: dict[str, object],
        tmp_path: Path,
    ) -> None:
        audio_path = tmp_path / "dialogue.wav"
        audio_path.write_bytes(b"test-audio")

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            return _completed(command, stdout=json.dumps({"mouthCues": [cue]}))

        with pytest.raises(StudioPluginError, match="finite and ordered") as exc_info:
            RhubarbLipSyncAdapter(runner=fake_runner).extract_visemes(audio_path)
        assert exc_info.value.retryable is False


class TestHeuristicLipSyncAdapter:
    def test_real_wav_has_contiguous_full_duration_coverage(self, tmp_path: Path) -> None:
        output_path = tmp_path / "dialogue.wav"
        audio = SilentWavTTSAdapter().synthesize_dialogue(
            "x" * 20,
            voice_id="offline",
            output_path=output_path,
        )

        cues = HeuristicLipSyncAdapter().extract_visemes(output_path)

        assert cues
        assert cues[0].start_ms == 0
        assert cues[-1].end_ms == audio.duration_ms == 1100
        assert all(cue.start_ms % 120 == 0 for cue in cues)
        assert all(
            current.end_ms == following.start_ms
            for current, following in pairwise(cues)
        )
        assert all(
            cue.end_ms - cue.start_ms == 120
            for cue in cues[:-1]
        )
        assert cues[-1].end_ms - cues[-1].start_ms == 20
        assert tuple(cue.mouth_shape for cue in cues) == (
            "X",
            "A",
            "B",
            "C",
            "D",
            "E",
            "F",
            "X",
            "X",
            "A",
        )
        assert all(cue.phoneme == cue.mouth_shape for cue in cues)

    def test_missing_file_is_non_retryable(self, tmp_path: Path) -> None:
        with pytest.raises(StudioPluginError, match="Audio file not found") as exc_info:
            HeuristicLipSyncAdapter().extract_visemes(tmp_path / "missing.wav")
        assert exc_info.value.retryable is False

    def test_invalid_wav_is_non_retryable(self, tmp_path: Path) -> None:
        invalid_path = tmp_path / "invalid.wav"
        invalid_path.write_bytes(b"not-a-wave")
        with pytest.raises(StudioPluginError, match="Invalid WAV") as exc_info:
            HeuristicLipSyncAdapter().extract_visemes(invalid_path)
        assert exc_info.value.retryable is False
