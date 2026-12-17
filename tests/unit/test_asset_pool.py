"""Tests for the thread-safe LRU PNG Flyweight pool."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from PIL import Image

from storyforge.domain.errors import AssetValidationError
from storyforge.infrastructure.asset_pool import AssetFlyweightPool


def _create_png(assets_dir: Path, asset_id: str, color: tuple[int, int, int, int]) -> None:
    assets_dir.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color).save(assets_dir / f"{asset_id}.png", format="PNG")


class TestAssetFlyweightPool:
    def test_cache_hit_returns_same_rgba_image_and_tracks_stats(
        self,
        tmp_path: Path,
    ) -> None:
        _create_png(tmp_path, "background", (20, 40, 60))
        pool = AssetFlyweightPool(assets_dir=tmp_path)

        first = pool.get_image("background")
        second = pool.get_image("background")

        assert first is second
        assert first.mode == "RGBA"
        assert first.size == (8, 6)
        assert pool.hits == 1
        assert pool.misses == 1
        assert pool.size == 1

    def test_lru_evicts_least_recently_used_entry(self, tmp_path: Path) -> None:
        for asset_id in ("a", "b", "c"):
            _create_png(tmp_path, asset_id, (10, 20, 30))
        pool = AssetFlyweightPool(assets_dir=tmp_path, max_entries=2)

        image_a = pool.get_image("a")
        image_b = pool.get_image("b")
        assert pool.get_image("a") is image_a
        image_c = pool.get_image("c")

        assert pool.get_image("a") is image_a
        assert pool.get_image("c") is image_c
        assert pool.get_image("b") is not image_b
        assert pool.size == 2
        assert pool.hits == 3
        assert pool.misses == 4

    @pytest.mark.parametrize(
        "asset_id",
        ["", "../secret", "nested/image", "nested\\image"],
    )
    def test_unsafe_asset_ids_raise_validation_error(
        self,
        asset_id: str,
        tmp_path: Path,
    ) -> None:
        pool = AssetFlyweightPool(assets_dir=tmp_path)
        with pytest.raises(AssetValidationError) as exc_info:
            pool.get_image(asset_id)
        assert exc_info.value.provider == "asset_pool"

    def test_absolute_asset_id_raises_validation_error(self, tmp_path: Path) -> None:
        pool = AssetFlyweightPool(assets_dir=tmp_path)
        with pytest.raises(AssetValidationError):
            pool.get_image(str((tmp_path / "image").resolve()))

    def test_missing_asset_raises_validation_error(self, tmp_path: Path) -> None:
        pool = AssetFlyweightPool(assets_dir=tmp_path)
        with pytest.raises(AssetValidationError, match="Asset not found"):
            pool.get_image("missing")

    def test_invalid_png_raises_validation_error(self, tmp_path: Path) -> None:
        tmp_path.joinpath("broken.png").write_bytes(b"not-a-png")
        pool = AssetFlyweightPool(assets_dir=tmp_path)
        with pytest.raises(AssetValidationError, match="Unable to load PNG"):
            pool.get_image("broken")
        assert pool.misses == 1
        assert pool.size == 0

    def test_concurrent_access_shares_one_image_and_consistent_stats(
        self,
        tmp_path: Path,
    ) -> None:
        _create_png(tmp_path, "shared", (30, 60, 90))
        pool = AssetFlyweightPool(assets_dir=tmp_path)

        with ThreadPoolExecutor(max_workers=8) as executor:
            images = tuple(executor.map(lambda _: pool.get_image("shared"), range(64)))

        assert all(image is images[0] for image in images)
        assert pool.misses == 1
        assert pool.hits == 63
        assert pool.size == 1

    def test_clear_empties_cache_and_resets_stats(self, tmp_path: Path) -> None:
        _create_png(tmp_path, "background", (20, 40, 60))
        pool = AssetFlyweightPool(assets_dir=tmp_path)
        pool.get_image("background")
        pool.get_image("background")

        pool.clear()

        assert pool.size == 0
        assert pool.hits == 0
        assert pool.misses == 0

    @pytest.mark.parametrize("max_entries", [0, -1])
    def test_invalid_max_entries(self, max_entries: int, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="max_entries"):
            AssetFlyweightPool(assets_dir=tmp_path, max_entries=max_entries)
