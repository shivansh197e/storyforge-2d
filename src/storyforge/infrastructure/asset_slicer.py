"""Sprite-sheet slicing and validated character-pack manifest persistence."""
from __future__ import annotations

import math
import shutil
from collections.abc import Callable
from pathlib import Path, PureWindowsPath

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from storyforge.domain.errors import StudioPluginError


def _validate_pose_name(pose: str) -> None:
    path = Path(pose)
    if not pose or pose in {".", ".."} or "\\" in pose or path.name != pose or path.drive:
        raise ValueError("Pose names must be non-empty filenames without path components.")


class CharacterPackManifest(BaseModel):
    """Serializable character-pack schema with relative image references."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    character_id: str = Field(min_length=1)
    display_name: str = Field(min_length=1)
    height_scale: float = Field(default=1.0, gt=0.1, le=2.5)
    poses: dict[str, str] = Field(min_length=1)
    viseme_mouths: dict[str, str] = Field(default_factory=dict)
    default_voice_id: str = "default"
    metadata: dict[str, object] = Field(default_factory=dict)


class AssetAutoSlicer:
    """Slice pose grids and package the resulting transparent PNG assets."""

    _PROVIDER = "asset_slicer"

    def __init__(
        self,
        bg_remover: Callable[[Image.Image], Image.Image] | None = None,
    ) -> None:
        self._bg_remover = bg_remover

    def remove_background(self, image: Image.Image, *, tolerance: int = 30) -> Image.Image:
        """Remove a uniform corner-colored background or use an injected remover."""
        rgba = image.convert("RGBA")
        if self._bg_remover is not None:
            return self._bg_remover(rgba)
        if rgba.width == 0 or rgba.height == 0:
            return rgba

        pixels = bytearray(rgba.tobytes())
        background_rgb = pixels[:3]
        tolerance_squared = tolerance * tolerance
        for index in range(0, len(pixels), 4):
            distance_squared = sum(
                (pixels[index + channel] - background_rgb[channel]) ** 2
                for channel in range(3)
            )
            if distance_squared <= tolerance_squared:
                pixels[index + 3] = 0
        return Image.frombytes("RGBA", rgba.size, bytes(pixels))

    def slice_pose_grid(
        self,
        sheet_path: Path,
        *,
        poses: tuple[str, ...],
        cols: int,
        output_dir: Path,
        target_height: int = 512,
    ) -> dict[str, Path]:
        """Slice, clean, crop, and proportionally scale each occupied grid cell."""
        if not poses:
            raise ValueError("poses must not be empty.")
        if cols < 1:
            raise ValueError("cols must be at least 1.")
        if target_height < 1:
            raise ValueError("target_height must be positive.")
        if not sheet_path.exists():
            raise FileNotFoundError(f"Sprite sheet not found: {sheet_path}")
        for pose in poses:
            _validate_pose_name(pose)

        output_dir.mkdir(parents=True, exist_ok=True)
        rows = math.ceil(len(poses) / cols)
        with Image.open(sheet_path) as source:
            sheet = source.convert("RGBA")

        pose_paths: dict[str, Path] = {}
        for index, pose in enumerate(poses):
            row, col = divmod(index, cols)
            box = self._cell_box(sheet.size, rows, cols, row, col)
            cell = self.remove_background(sheet.crop(box))
            cell = self._crop_and_scale(cell, target_height)
            output_path = output_dir / f"{pose}.png"
            cell.save(output_path, format="PNG")
            pose_paths[pose] = output_path
        return pose_paths

    @staticmethod
    def _cell_box(
        sheet_size: tuple[int, int],
        rows: int,
        cols: int,
        row: int,
        col: int,
    ) -> tuple[int, int, int, int]:
        width, height = sheet_size
        left = col * width // cols
        right = (col + 1) * width // cols
        top = row * height // rows
        bottom = (row + 1) * height // rows
        return left, top, right, bottom

    @staticmethod
    def _crop_and_scale(image: Image.Image, target_height: int) -> Image.Image:
        bounds = image.getbbox()
        if bounds is None:
            return image
        cropped = image.crop(bounds)
        target_width = max(1, round(cropped.width * target_height / cropped.height))
        return cropped.resize((target_width, target_height), Image.Resampling.LANCZOS)

    def build_character_pack(
        self,
        *,
        character_id: str,
        display_name: str,
        pose_paths: dict[str, Path],
        pack_dir: Path,
        height_scale: float = 1.0,
        viseme_mouths: dict[str, str] | None = None,
        default_voice_id: str = "default",
    ) -> CharacterPackManifest:
        """Copy pose assets into a pack and write its frozen JSON manifest."""
        pose_filenames = {pose: path.name for pose, path in pose_paths.items()}
        if len(set(pose_filenames.values())) != len(pose_filenames):
            raise ValueError("Pose asset filenames must be unique within a character pack.")
        manifest = CharacterPackManifest(
            character_id=character_id,
            display_name=display_name,
            height_scale=height_scale,
            poses=pose_filenames,
            viseme_mouths=viseme_mouths or {},
            default_voice_id=default_voice_id,
        )
        pack_dir.mkdir(parents=True, exist_ok=True)
        for pose, source_path in pose_paths.items():
            destination = pack_dir / manifest.poses[pose]
            if source_path.resolve() != destination.resolve():
                shutil.copyfile(source_path, destination)
        manifest_path = pack_dir / "character_pack.json"
        manifest_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        return manifest

    def load_character_pack(self, pack_dir: Path) -> CharacterPackManifest:
        """Load a manifest and verify that all pose files stay inside its pack."""
        manifest_path = pack_dir / "character_pack.json"
        try:
            manifest = CharacterPackManifest.model_validate_json(
                manifest_path.read_text(encoding="utf-8")
            )
        except (OSError, ValidationError) as err:
            raise StudioPluginError(
                f"Invalid or missing character pack manifest: {manifest_path}",
                provider=self._PROVIDER,
                retryable=False,
            ) from err

        pack_root = pack_dir.resolve()
        for pose, filename in manifest.poses.items():
            if Path(filename).is_absolute() or PureWindowsPath(filename).drive:
                raise StudioPluginError(
                    f"Pose file for '{pose}' must use a relative path: {filename}",
                    provider=self._PROVIDER,
                    retryable=False,
                )
            asset_path = (pack_dir / filename).resolve()
            if not asset_path.is_relative_to(pack_root) or not asset_path.is_file():
                raise StudioPluginError(
                    f"Pose file for '{pose}' is missing or outside the pack: {filename}",
                    provider=self._PROVIDER,
                    retryable=False,
                )
        return manifest
