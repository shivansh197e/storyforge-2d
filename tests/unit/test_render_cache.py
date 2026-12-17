"""Tests for content-addressed scene chunk caching and cache invalidation."""
from __future__ import annotations

import copy
from pathlib import Path

from storyforge.domain.protocols import IRenderBackend, RenderChunkResult
from storyforge.infrastructure.render_cache import ContentAddressedRenderProxy


def _scene_ir() -> dict[str, object]:
    return {
        "scene_id": "scene-1",
        "shots": [
            {
                "shot_id": "shot-1",
                "duration_sec": 1.0,
                "background_id": "background",
                "dialogue": [
                    {"speaker_id": "narrator", "text": "Hello", "pose_id": "hero"}
                ],
            }
        ],
    }


class FakeRenderBackend(IRenderBackend):
    def __init__(self) -> None:
        self.render_calls: list[dict[str, object]] = []
        self.mux_calls: list[tuple[tuple[Path, ...], Path, Path]] = []

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        self.render_calls.append(copy.deepcopy(scene_ir))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(f"chunk-{len(self.render_calls)}".encode())
        return RenderChunkResult(
            chunk_path=output_path,
            duration_ms=1500,
            frame_count=36,
            metadata={"scene_id": str(scene_ir["scene_id"]), "call": len(self.render_calls)},
        )

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        self.mux_calls.append((chunk_paths, master_audio, output_path))
        return output_path


def _proxy(
    inner: IRenderBackend,
    tmp_path: Path,
) -> ContentAddressedRenderProxy:
    return ContentAddressedRenderProxy(
        inner=inner,
        cache_dir=tmp_path / "cache",
        assets_dir=tmp_path / "assets",
    )


class TestContentAddressedRenderProxy:
    def test_cache_miss_then_hit_copies_identical_mp4(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        (assets_dir / "background.png").write_bytes(b"background-v1")
        (assets_dir / "hero.png").write_bytes(b"hero-v1")
        inner = FakeRenderBackend()
        proxy = _proxy(inner, tmp_path)
        scene_ir = _scene_ir()

        first = proxy.render_scene_chunk(scene_ir, output_path=tmp_path / "first.mp4")
        second = proxy.render_scene_chunk(scene_ir, output_path=tmp_path / "nested" / "second.mp4")

        assert len(inner.render_calls) == 1
        assert proxy.cache_misses == 1
        assert proxy.cache_hits == 1
        assert first.chunk_path.read_bytes() == b"chunk-1"
        assert second.chunk_path.read_bytes() == first.chunk_path.read_bytes()
        assert second.duration_ms == first.duration_ms == 1500
        assert second.frame_count == first.frame_count == 36
        assert second.metadata == first.metadata

    def test_modifying_scene_ir_invalidates_cache(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        (assets_dir / "background.png").write_bytes(b"background-v1")
        inner = FakeRenderBackend()
        proxy = _proxy(inner, tmp_path)
        scene_ir = _scene_ir()
        proxy.render_scene_chunk(scene_ir, output_path=tmp_path / "first.mp4")

        modified_scene = copy.deepcopy(scene_ir)
        shots = modified_scene["shots"]
        assert isinstance(shots, list)
        shots[0]["duration_sec"] = 2.0
        proxy.render_scene_chunk(modified_scene, output_path=tmp_path / "second.mp4")

        assert len(inner.render_calls) == 2
        assert proxy.cache_misses == 2
        assert proxy.cache_hits == 0

    def test_modifying_background_bytes_invalidates_merkle_dag(self, tmp_path: Path) -> None:
        assets_dir = tmp_path / "assets"
        assets_dir.mkdir()
        background_path = assets_dir / "background.png"
        background_path.write_bytes(b"background-v1")
        inner = FakeRenderBackend()
        proxy = _proxy(inner, tmp_path)
        scene_ir = _scene_ir()
        proxy.render_scene_chunk(scene_ir, output_path=tmp_path / "first.mp4")

        background_path.write_bytes(b"background-v2")
        proxy.render_scene_chunk(scene_ir, output_path=tmp_path / "second.mp4")

        assert len(inner.render_calls) == 2
        assert proxy.cache_misses == 2
        assert proxy.cache_hits == 0
        assert (tmp_path / "second.mp4").read_bytes() == b"chunk-2"

    def test_mux_master_video_delegates_directly(self, tmp_path: Path) -> None:
        inner = FakeRenderBackend()
        proxy = _proxy(inner, tmp_path)
        chunks = (tmp_path / "first.mp4", tmp_path / "second.mp4")
        master_audio = tmp_path / "master.wav"
        output_path = tmp_path / "master.mp4"

        result = proxy.mux_master_video(
            chunks,
            master_audio=master_audio,
            output_path=output_path,
        )

        assert result == output_path
        assert inner.mux_calls == [(chunks, master_audio, output_path)]
