"""Bounded zero-copy frame streaming and FFmpeg codec capability detection."""
from __future__ import annotations

import queue
import subprocess
import threading
from collections.abc import Callable, Iterable


def detect_best_video_codec(
    *,
    ffmpeg_bin: str = "ffmpeg",
    runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
) -> str:
    """Prefer NVIDIA H.264 when FFmpeg advertises it, otherwise use libx264."""
    process_runner = runner or subprocess.run
    try:
        completed = process_runner(
            [ffmpeg_bin, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return "libx264"
    if completed.returncode == 0 and "h264_nvenc" in completed.stdout:
        return "h264_nvenc"
    return "libx264"


class BoundedFramePipe:
    """Stream frames through a bounded producer/consumer ring queue."""

    def __init__(self, *, max_buffered_frames: int = 32) -> None:
        if max_buffered_frames < 1:
            raise ValueError("max_buffered_frames must be at least 1")
        self._max_buffered_frames = max_buffered_frames

    def stream_frames(
        self,
        frames: Iterable[bytes | bytearray | memoryview],
        *,
        sink: Callable[[memoryview], None],
    ) -> int:
        """Pass zero-copy memory views to sink in order and return frame count."""
        frame_queue: queue.Queue[memoryview | None] = queue.Queue(
            maxsize=self._max_buffered_frames
        )
        producer_errors: list[BaseException] = []

        def produce() -> None:
            try:
                for frame in frames:
                    frame_queue.put(memoryview(frame))
            except BaseException as err:
                producer_errors.append(err)
            finally:
                frame_queue.put(None)

        producer_thread = threading.Thread(target=produce)
        producer_thread.start()
        frame_count = 0
        try:
            while True:
                view = frame_queue.get()
                if view is None:
                    break
                sink(view)
                frame_count += 1
        except BaseException:
            self._drain_until_sentinel(frame_queue)
            producer_thread.join()
            raise
        producer_thread.join()
        if producer_errors:
            raise producer_errors[0]
        return frame_count

    @staticmethod
    def _drain_until_sentinel(frame_queue: queue.Queue[memoryview | None]) -> None:
        while frame_queue.get() is not None:
            pass
