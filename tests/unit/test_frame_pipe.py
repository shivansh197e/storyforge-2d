"""Tests for codec detection and bounded zero-copy frame streaming."""
from __future__ import annotations

import subprocess
from collections.abc import Iterator

import pytest

from storyforge.infrastructure.frame_pipe import BoundedFramePipe, detect_best_video_codec


def _completed(
    command: list[str],
    stdout: str,
    returncode: int = 0,
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(command, returncode, stdout=stdout, stderr="")


class TestVideoCodecDetection:
    def test_detects_nvenc_and_invokes_encoder_listing(self) -> None:
        calls: list[tuple[list[str], dict[str, object]]] = []

        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            calls.append((command, kwargs))
            return _completed(command, "V..... h264_nvenc\n")

        assert detect_best_video_codec(runner=fake_runner) == "h264_nvenc"
        assert calls == [
            (
                ["ffmpeg", "-hide_banner", "-encoders"],
                {"capture_output": True, "text": True, "check": False},
            )
        ]

    def test_falls_back_to_libx264_when_nvenc_is_absent(self) -> None:
        def fake_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            return _completed(command, "V..... libx264\n")

        assert detect_best_video_codec(runner=fake_runner) == "libx264"

    def test_falls_back_to_libx264_when_ffmpeg_is_missing(self) -> None:
        def missing_runner(
            command: list[str],
            **kwargs: object,
        ) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError(command[0])

        assert detect_best_video_codec(runner=missing_runner) == "libx264"


class TestBoundedFramePipe:
    def test_streams_exact_memoryviews_in_order_without_copying(self) -> None:
        mutable_frame = bytearray(b"two")
        frames = [b"one", mutable_frame, memoryview(b"three")]
        received: list[bytes] = []
        views: list[memoryview] = []

        def sink(view: memoryview) -> None:
            views.append(view)
            received.append(view.tobytes())
            if len(received) == 2:
                view[0] = ord("T")

        count = BoundedFramePipe(max_buffered_frames=2).stream_frames(frames, sink=sink)

        assert count == 3
        assert received == [b"one", b"two", b"three"]
        assert all(isinstance(view, memoryview) for view in views)
        assert mutable_frame == bytearray(b"Two")

    def test_propagates_producer_exception_after_joining(self) -> None:
        received: list[bytes] = []

        def frames() -> Iterator[bytes]:
            yield b"first"
            raise RuntimeError("producer failed")

        with pytest.raises(RuntimeError, match="producer failed"):
            BoundedFramePipe(max_buffered_frames=1).stream_frames(
                frames(),
                sink=lambda view: received.append(view.tobytes()),
            )
        assert received == [b"first"]

    def test_sink_exception_does_not_leave_producer_blocked(self) -> None:
        def sink(view: memoryview) -> None:
            raise RuntimeError("sink failed")

        with pytest.raises(RuntimeError, match="sink failed"):
            BoundedFramePipe(max_buffered_frames=1).stream_frames(
                [b"one", b"two", b"three"],
                sink=sink,
            )

    @pytest.mark.parametrize("max_buffered_frames", [0, -1])
    def test_invalid_queue_capacity(self, max_buffered_frames: int) -> None:
        with pytest.raises(ValueError, match="max_buffered_frames"):
            BoundedFramePipe(max_buffered_frames=max_buffered_frames)
