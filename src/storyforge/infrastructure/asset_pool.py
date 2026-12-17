"""Thread-safe in-memory Flyweight cache for reusable RGBA PNG assets."""
from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

from PIL import Image

from storyforge.domain.errors import AssetValidationError


class AssetFlyweightPool:
    """Share detached in-memory PNG images with thread-safe LRU eviction."""

    _PROVIDER = "asset_pool"

    def __init__(self, *, assets_dir: Path, max_entries: int = 256) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self._assets_dir = assets_dir
        self._max_entries = max_entries
        self._cache: OrderedDict[str, Image.Image] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get_image(self, asset_id: str) -> Image.Image:
        """Return a cached RGBA image or load it from a safe PNG identifier."""
        resolved = self._resolve_asset(asset_id)
        with self._lock:
            cached = self._cache.get(asset_id)
            if cached is not None:
                self._cache.move_to_end(asset_id)
                self._hits += 1
                return cached

            self._misses += 1
            try:
                with Image.open(resolved) as source, source.convert("RGBA") as converted:
                    image = converted.copy()
            except (OSError, ValueError) as err:
                raise AssetValidationError(
                    f"Unable to load PNG asset: {asset_id}",
                    provider=self._PROVIDER,
                ) from err
            self._cache[asset_id] = image
            if len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
            return image

    @property
    def hits(self) -> int:
        """Number of cache hits."""
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        """Number of cache misses."""
        with self._lock:
            return self._misses

    @property
    def size(self) -> int:
        """Current number of cached images."""
        with self._lock:
            return len(self._cache)

    def clear(self) -> None:
        """Clear cached images and reset access statistics."""
        with self._lock:
            self._cache.clear()
            self._hits = 0
            self._misses = 0

    def _resolve_asset(self, asset_id: str) -> Path:
        if (
            not asset_id
            or Path(asset_id).is_absolute()
            or any(token in asset_id for token in ("..", "/", "\\"))
        ):
            raise AssetValidationError(
                f"Invalid asset ID: {asset_id!r}",
                provider=self._PROVIDER,
            )
        assets_root = self._assets_dir.resolve()
        resolved = (self._assets_dir / f"{asset_id}.png").resolve()
        if not resolved.is_relative_to(assets_root) or not resolved.is_file():
            raise AssetValidationError(
                f"Asset not found or outside assets directory: {asset_id}",
                provider=self._PROVIDER,
            )
        return resolved
