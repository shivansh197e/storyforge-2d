"""Tests for Microkernel Plugin Registry."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from storyforge.infrastructure.plugin_registry import PluginRegistry


class TestPluginRegistry:
    """Tests for PluginRegistry."""

    def test_register_and_resolve(self) -> None:
        """Register and resolve a factory."""
        registry = PluginRegistry()

        def make_greeter(name: str) -> str:
            return f"Hello, {name}!"

        registry.register("greeters", "formal", make_greeter)
        result = registry.resolve("greeters", "formal", name="Alice")
        assert result == "Hello, Alice!"

    def test_register_duplicate_raises(self) -> None:
        """Registering duplicate name raises ValueError."""
        registry = PluginRegistry()
        registry.register("cat", "name", lambda: None)
        with pytest.raises(ValueError, match="already registered"):
            registry.register("cat", "name", lambda: None)

    def test_resolve_missing_category_raises(self) -> None:
        """Resolving missing category raises KeyError."""
        registry = PluginRegistry()
        with pytest.raises(KeyError, match="Category 'missing' not registered"):
            registry.resolve("missing", "name")

    def test_resolve_missing_name_raises(self) -> None:
        """Resolving missing name raises KeyError with available list."""
        registry = PluginRegistry()
        registry.register("cat", "a", lambda: None)
        registry.register("cat", "b", lambda: None)
        with pytest.raises(KeyError) as exc:
            registry.resolve("cat", "missing")
        assert "missing" in str(exc.value)
        assert "a" in str(exc.value)
        assert "b" in str(exc.value)

    def test_list_registered(self) -> None:
        """List registered names for category."""
        registry = PluginRegistry()
        registry.register("cat", "b", lambda: None)
        registry.register("cat", "a", lambda: None)
        assert registry.list_registered("cat") == ["a", "b"]
        assert registry.list_registered("missing") == []

    def test_multiple_categories(self) -> None:
        """Multiple categories are isolated."""
        registry = PluginRegistry()
        registry.register("cat1", "name", lambda: "cat1")
        registry.register("cat2", "name", lambda: "cat2")
        assert registry.resolve("cat1", "name") == "cat1"
        assert registry.resolve("cat2", "name") == "cat2"


class TestDiscoverStylePacks:
    """Tests for discover_style_packs."""

    def test_discovers_public_packs(self, tmp_path: Path) -> None:
        """Discovers pack directories in public dir."""
        public = tmp_path / "public"
        public.mkdir()
        (public / "pack1").mkdir()
        (public / "pack2").mkdir()
        (public / ".hidden").mkdir()  # Should be skipped
        (public / "not_a_dir.txt").write_text("")  # Should be skipped

        registry = PluginRegistry()
        packs = registry.discover_style_packs(public)

        assert set(packs.keys()) == {"pack1", "pack2"}
        assert packs["pack1"].name == "pack1"
        assert packs["pack2"].name == "pack2"

    def test_env_var_overrides_public(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Private paths from env var override public by pack name."""
        public = tmp_path / "public"
        public.mkdir()
        (public / "pack1").mkdir()
        (public / "pack2").mkdir()

        private = tmp_path / "private"
        private.mkdir()
        (private / "pack1").mkdir()  # Same name, different path
        (private / "pack3").mkdir()

        monkeypatch.setenv("STORYFORGE_STYLE_PATHS", str(private))

        registry = PluginRegistry()
        packs = registry.discover_style_packs(public)

        # pack1 from private overrides public
        assert packs["pack1"] == private / "pack1"
        # pack2 from public (no override)
        assert packs["pack2"] == public / "pack2"
        # pack3 from private (new)
        assert packs["pack3"] == private / "pack3"

    def test_multiple_env_paths_separated_by_pathsep(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Multiple paths in env var are split by os.pathsep."""
        public = tmp_path / "public"
        public.mkdir()
        (public / "base").mkdir()

        private1 = tmp_path / "private1"
        private1.mkdir()
        (private1 / "extra1").mkdir()

        private2 = tmp_path / "private2"
        private2.mkdir()
        (private2 / "extra2").mkdir()

        monkeypatch.setenv("STORYFORGE_STYLE_PATHS", f"{private1}{os.pathsep}{private2}")

        registry = PluginRegistry()
        packs = registry.discover_style_packs(public)

        assert "base" in packs
        assert "extra1" in packs
        assert "extra2" in packs

    def test_nonexistent_paths_skipped_gracefully(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-existent paths in env var are skipped without error."""
        public = tmp_path / "public"
        public.mkdir()
        (public / "pack1").mkdir()

        monkeypatch.setenv("STORYFORGE_STYLE_PATHS", "/nonexistent/path")

        registry = PluginRegistry()
        packs = registry.discover_style_packs(public)

        assert packs == {"pack1": public / "pack1"}

    def test_empty_env_var_works(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Empty env var works (only public scanned)."""
        public = tmp_path / "public"
        public.mkdir()
        (public / "pack1").mkdir()

        monkeypatch.setenv("STORYFORGE_STYLE_PATHS", "")

        registry = PluginRegistry()
        packs = registry.discover_style_packs(public)

        assert packs == {"pack1": public / "pack1"}

    def test_custom_env_var_name(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Custom env_var parameter is respected."""
        public = tmp_path / "public"
        public.mkdir()
        (public / "pack1").mkdir()

        custom = tmp_path / "custom"
        custom.mkdir()
        (custom / "pack2").mkdir()

        monkeypatch.setenv("CUSTOM_STYLE_PATHS", str(custom))

        registry = PluginRegistry()
        packs = registry.discover_style_packs(public, env_var="CUSTOM_STYLE_PATHS")

        assert "pack1" in packs
        assert "pack2" in packs

    def test_trailing_pathsep_and_blank_segments_ignored(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Trailing pathsep or blank segments in env var do not pick up CWD."""
        public = tmp_path / "public"
        public.mkdir()
        (public / "pack1").mkdir()

        private = tmp_path / "private"
        private.mkdir()
        (private / "pack2").mkdir()

        # Trailing pathsep creates empty segment; also test blank segment in middle
        monkeypatch.setenv("STORYFORGE_STYLE_PATHS", f"{private}{os.pathsep}{os.pathsep}")

        registry = PluginRegistry()
        packs = registry.discover_style_packs(public)

        # Should find pack1 from public and pack2 from private
        # Should NOT pick up any CWD directories (which would be empty or random)
        assert "pack1" in packs
        assert "pack2" in packs
        assert packs["pack2"] == private / "pack2"