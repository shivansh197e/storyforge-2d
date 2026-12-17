"""Content-addressed Merkle DAG cache for rendered scene chunks."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

from pydantic import ValidationError

from storyforge.domain.ir import SceneIR
from storyforge.domain.protocols import IRenderBackend, RenderChunkResult


class ContentAddressedRenderProxy(IRenderBackend):
    """Reuse scene chunks while scene content and referenced assets stay unchanged."""

    def __init__(self, *, inner: IRenderBackend, cache_dir: Path, assets_dir: Path) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._assets_dir = assets_dir
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._cache_hits = 0
        self._cache_misses = 0

    @property
    def cache_hits(self) -> int:
        """Number of chunks served from the content-addressed cache."""
        return self._cache_hits

    @property
    def cache_misses(self) -> int:
        """Number of chunks rendered by the inner backend."""
        return self._cache_misses

    def _compute_dag_hash(self, scene_ir: dict[str, object]) -> str:
        scene = SceneIR.model_validate(scene_ir)
        asset_ids = sorted(
            {
                asset_id
                for shot in scene.shots
                for asset_id in (
                    shot.background_id,
                    *(line.pose_id for line in shot.dialogue),
                )
            }
        )
        assets_root = self._assets_dir.resolve()
        asset_hashes: dict[str, str] = {}
        for asset_id in asset_ids:
            asset_path = (self._assets_dir / f"{asset_id}.png").resolve()
            if asset_path.is_relative_to(assets_root) and asset_path.is_file():
                asset_hashes[asset_id] = hashlib.sha256(asset_path.read_bytes()).hexdigest()
        canonical = json.dumps(
            {"scene_ir": scene_ir, "asset_hashes": asset_hashes},
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def render_scene_chunk(
        self,
        scene_ir: dict[str, object],
        *,
        output_path: Path,
    ) -> RenderChunkResult:
        """Return a cached chunk or render and atomically cache a new one."""
        try:
            dag_hash = self._compute_dag_hash(scene_ir)
        except ValidationError:
            return self._inner.render_scene_chunk(scene_ir, output_path=output_path)

        cached_mp4 = self._cache_dir / f"{dag_hash}.mp4"
        cached_meta = self._cache_dir / f"{dag_hash}.meta.json"
        cached_metadata = self._read_cached_metadata(cached_meta) if cached_mp4.is_file() else None
        if cached_metadata is not None:
            duration_ms, frame_count, metadata = cached_metadata
            output_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cached_mp4, output_path)
            self._cache_hits += 1
            return RenderChunkResult(
                chunk_path=output_path,
                duration_ms=duration_ms,
                frame_count=frame_count,
                metadata=metadata,
            )

        self._cache_misses += 1
        result = self._inner.render_scene_chunk(scene_ir, output_path=output_path)
        if result.chunk_path.is_file():
            self._persist_cache(dag_hash, result, cached_mp4, cached_meta)
        return result

    def mux_master_video(
        self,
        chunk_paths: tuple[Path, ...],
        *,
        master_audio: Path,
        output_path: Path,
    ) -> Path:
        """Delegate master muxing without caching the assembled episode."""
        return self._inner.mux_master_video(
            chunk_paths,
            master_audio=master_audio,
            output_path=output_path,
        )

    @staticmethod
    def _read_cached_metadata(
        cached_meta: Path,
    ) -> tuple[int, int, dict[str, object]] | None:
        try:
            data: object = json.loads(cached_meta.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        duration_ms = data.get("duration_ms")
        frame_count = data.get("frame_count")
        metadata = data.get("metadata")
        if (
            not isinstance(duration_ms, int)
            or isinstance(duration_ms, bool)
            or not isinstance(frame_count, int)
            or isinstance(frame_count, bool)
            or not isinstance(metadata, dict)
        ):
            return None
        return duration_ms, frame_count, metadata

    def _persist_cache(
        self,
        dag_hash: str,
        result: RenderChunkResult,
        cached_mp4: Path,
        cached_meta: Path,
    ) -> None:
        temporary_id = f".{dag_hash}.{uuid4().hex}"
        temp_mp4 = self._cache_dir / f"{temporary_id}.mp4.tmp"
        temp_meta = self._cache_dir / f"{temporary_id}.meta.tmp"
        try:
            shutil.copyfile(result.chunk_path, temp_mp4)
            os.replace(temp_mp4, cached_mp4)
            temp_meta.write_text(
                json.dumps(
                    {
                        "duration_ms": result.duration_ms,
                        "frame_count": result.frame_count,
                        "metadata": result.metadata,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )
            os.replace(temp_meta, cached_meta)
        finally:
            temp_mp4.unlink(missing_ok=True)
            temp_meta.unlink(missing_ok=True)
