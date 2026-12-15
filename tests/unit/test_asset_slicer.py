"""Tests for real Pillow sprite slicing and character-pack manifests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from storyforge.domain.errors import StudioPluginError
from storyforge.infrastructure.asset_slicer import AssetAutoSlicer, CharacterPackManifest


def _write_sprite_sheet(path: Path, *, blank: bool = False) -> Path:
    cell_size = 120
    sheet = Image.new("RGB", (cell_size * 2, cell_size * 2), "white")
    draw = ImageDraw.Draw(sheet)
    colors = ("#cf4c45", "#3679b9", "#4d9a62", "#9a62b4")
    if not blank:
        for index, color in enumerate(colors):
            left = (index % 2) * cell_size + 20
            top = (index // 2) * cell_size + 15
            draw.rectangle((left, top, left + 69, top + 79), fill=color)
    sheet.save(path, format="PNG")
    return path


class TestRemoveBackground:
    def test_corner_color_fallback_uses_euclidean_tolerance(self) -> None:
        image = Image.new("RGB", (12, 12), "white")
        image.putpixel((1, 1), (250, 250, 250))
        image.putpixel((5, 5), (40, 120, 180))
        result = AssetAutoSlicer().remove_background(image, tolerance=30)

        assert result.mode == "RGBA"
        assert result.getpixel((0, 0))[3] == 0
        assert result.getpixel((1, 1))[3] == 0
        assert result.getpixel((5, 5)) == (40, 120, 180, 255)

    def test_injected_background_remover_receives_rgba_and_controls_output(self) -> None:
        observed_modes: list[str] = []

        def custom_remover(image: Image.Image) -> Image.Image:
            observed_modes.append(image.mode)
            output = image.copy()
            output.putalpha(128)
            return output

        source = Image.new("RGB", (8, 6), "white")
        result = AssetAutoSlicer(bg_remover=custom_remover).remove_background(source)

        assert observed_modes == ["RGBA"]
        assert result.mode == "RGBA"
        assert result.getpixel((0, 0)) == (255, 255, 255, 128)

    def test_empty_image_is_returned_without_sampling_a_corner(self) -> None:
        result = AssetAutoSlicer().remove_background(Image.new("RGB", (0, 0)))
        assert result.mode == "RGBA"
        assert result.size == (0, 0)


class TestSlicePoseGrid:
    def test_slices_crops_and_scales_real_two_by_two_sheet(self, tmp_path: Path) -> None:
        sheet_path = _write_sprite_sheet(tmp_path / "sheet.png")
        output_dir = tmp_path / "poses"
        poses = ("idle", "wave", "walk", "jump")
        result = AssetAutoSlicer().slice_pose_grid(
            sheet_path,
            poses=poses,
            cols=2,
            output_dir=output_dir,
            target_height=64,
        )

        assert set(result) == set(poses)
        for pose, path in result.items():
            assert path == output_dir / f"{pose}.png"
            with Image.open(path) as image:
                assert image.mode == "RGBA"
                assert image.height == 64
                assert image.width == round(70 * 64 / 80)
                assert image.getchannel("A").getextrema() == (255, 255)
                assert image.getpixel((0, 0))[:3] != (255, 255, 255)

    def test_blank_cells_stay_transparent_without_resize(self, tmp_path: Path) -> None:
        sheet_path = _write_sprite_sheet(tmp_path / "blank.png", blank=True)
        result = AssetAutoSlicer().slice_pose_grid(
            sheet_path,
            poses=("blank",),
            cols=1,
            output_dir=tmp_path / "blank_poses",
            target_height=64,
        )
        with Image.open(result["blank"]) as image:
            assert image.size == (240, 240)
            assert image.getchannel("A").getextrema() == (0, 0)

    @pytest.mark.parametrize(
        ("poses", "cols", "target_height", "match"),
        [
            ((), 2, 64, "poses"),
            (("idle",), 0, 64, "cols"),
            (("idle",), 2, 0, "target_height"),
        ],
    )
    def test_argument_validation(
        self,
        poses: tuple[str, ...],
        cols: int,
        target_height: int,
        match: str,
        tmp_path: Path,
    ) -> None:
        sheet_path = _write_sprite_sheet(tmp_path / "sheet.png")
        with pytest.raises(ValueError, match=match):
            AssetAutoSlicer().slice_pose_grid(
                sheet_path,
                poses=poses,
                cols=cols,
                output_dir=tmp_path / "poses",
                target_height=target_height,
            )

    def test_pose_name_cannot_escape_output_directory(self, tmp_path: Path) -> None:
        sheet_path = _write_sprite_sheet(tmp_path / "sheet.png")
        with pytest.raises(ValueError, match="Pose names"):
            AssetAutoSlicer().slice_pose_grid(
                sheet_path,
                poses=("../escape",),
                cols=1,
                output_dir=tmp_path / "poses",
            )
        assert not (tmp_path / "escape.png").exists()

    def test_missing_sheet_raises_file_not_found(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            AssetAutoSlicer().slice_pose_grid(
                tmp_path / "missing.png",
                poses=("idle",),
                cols=1,
                output_dir=tmp_path / "poses",
            )


class TestCharacterPack:
    def test_build_and_load_round_trip_copies_pose_assets(self, tmp_path: Path) -> None:
        source_dir = tmp_path / "source"
        source_dir.mkdir()
        pose_paths = {
            pose: source_dir / f"{pose}.png"
            for pose in ("idle", "wave")
        }
        for index, path in enumerate(pose_paths.values()):
            Image.new("RGBA", (10 + index, 12), (50, 100, 150, 255)).save(path)

        pack_dir = tmp_path / "pack"
        slicer = AssetAutoSlicer()
        built = slicer.build_character_pack(
            character_id="generic_sprite",
            display_name="Generic Sprite",
            pose_paths=pose_paths,
            pack_dir=pack_dir,
            height_scale=1.25,
            viseme_mouths={"A": "mouth_a.png", "X": "mouth_x.png"},
            default_voice_id="generic-voice",
        )
        loaded = slicer.load_character_pack(pack_dir)

        assert loaded == built
        assert loaded.character_id == "generic_sprite"
        assert loaded.height_scale == 1.25
        assert loaded.viseme_mouths == {"A": "mouth_a.png", "X": "mouth_x.png"}
        assert loaded.default_voice_id == "generic-voice"
        assert loaded.metadata == {}
        assert (pack_dir / "character_pack.json").is_file()
        for filename in loaded.poses.values():
            assert (pack_dir / filename).is_file()
        assert built.model_config["frozen"] is True
        assert built.model_config["extra"] == "forbid"

    def test_build_rejects_duplicate_pose_basenames(self, tmp_path: Path) -> None:
        first_dir = tmp_path / "first"
        second_dir = tmp_path / "second"
        first_dir.mkdir()
        second_dir.mkdir()
        first_path = first_dir / "shared.png"
        second_path = second_dir / "shared.png"
        Image.new("RGBA", (10, 10), (255, 0, 0, 255)).save(first_path)
        Image.new("RGBA", (10, 10), (0, 255, 0, 255)).save(second_path)

        with pytest.raises(ValueError, match="must be unique"):
            AssetAutoSlicer().build_character_pack(
                character_id="shape",
                display_name="Shape",
                pose_paths={"idle": first_path, "wave": second_path},
                pack_dir=tmp_path / "pack",
            )
        assert not (tmp_path / "pack").exists()

    def test_build_supports_default_optional_fields(self, tmp_path: Path) -> None:
        pose_path = tmp_path / "idle.png"
        Image.new("RGBA", (10, 10)).save(pose_path)
        manifest = AssetAutoSlicer().build_character_pack(
            character_id="shape",
            display_name="Shape",
            pose_paths={"idle": pose_path},
            pack_dir=tmp_path / "pack",
        )
        assert manifest.height_scale == 1.0
        assert manifest.viseme_mouths == {}
        assert manifest.default_voice_id == "default"

    def test_load_missing_pose_file_raises_plugin_error(self, tmp_path: Path) -> None:
        pose_path = tmp_path / "idle.png"
        Image.new("RGBA", (10, 10)).save(pose_path)
        slicer = AssetAutoSlicer()
        slicer.build_character_pack(
            character_id="shape",
            display_name="Shape",
            pose_paths={"idle": pose_path},
            pack_dir=tmp_path / "pack",
        )
        (tmp_path / "pack" / "idle.png").unlink()

        with pytest.raises(StudioPluginError, match="idle") as exc_info:
            slicer.load_character_pack(tmp_path / "pack")
        assert exc_info.value.retryable is False

    def test_load_rejects_pose_path_outside_pack(self, tmp_path: Path) -> None:
        Image.new("RGBA", (10, 10)).save(tmp_path / "outside.png")
        pack_dir = tmp_path / "pack"
        pack_dir.mkdir()
        (pack_dir / "character_pack.json").write_text(
            json.dumps(
                {
                    "character_id": "shape",
                    "display_name": "Shape",
                    "poses": {"idle": "../outside.png"},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(StudioPluginError, match="outside"):
            AssetAutoSlicer().load_character_pack(pack_dir)

    def test_load_rejects_absolute_pose_path_inside_pack(self, tmp_path: Path) -> None:
        pack_dir = tmp_path / "pack"
        pack_dir.mkdir()
        pose_path = pack_dir / "idle.png"
        Image.new("RGBA", (10, 10)).save(pose_path)
        (pack_dir / "character_pack.json").write_text(
            json.dumps(
                {
                    "character_id": "shape",
                    "display_name": "Shape",
                    "poses": {"idle": str(pose_path.resolve())},
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(StudioPluginError, match="relative path"):
            AssetAutoSlicer().load_character_pack(pack_dir)

    @pytest.mark.parametrize(
        "contents",
        [
            "not-json",
            "{}",
            json.dumps(
                {
                    "character_id": "",
                    "display_name": "Shape",
                    "poses": {"idle": "idle.png"},
                }
            ),
        ],
    )
    def test_load_invalid_or_missing_manifest(self, contents: str, tmp_path: Path) -> None:
        (tmp_path / "character_pack.json").write_text(contents, encoding="utf-8")
        with pytest.raises(StudioPluginError, match="Invalid or missing"):
            AssetAutoSlicer().load_character_pack(tmp_path)

    def test_load_absent_manifest_file(self, tmp_path: Path) -> None:
        with pytest.raises(StudioPluginError, match="Invalid or missing"):
            AssetAutoSlicer().load_character_pack(tmp_path)

    @pytest.mark.parametrize(
        "overrides",
        [
            {"character_id": ""},
            {"display_name": ""},
            {"height_scale": 0.1},
            {"height_scale": 2.6},
            {"poses": {}},
            {"unexpected": True},
        ],
    )
    def test_manifest_schema_validation(self, overrides: dict[str, object]) -> None:
        values: dict[str, object] = {
            "character_id": "shape",
            "display_name": "Shape",
            "poses": {"idle": "idle.png"},
        }
        values.update(overrides)
        with pytest.raises(ValidationError):
            CharacterPackManifest.model_validate(values)
