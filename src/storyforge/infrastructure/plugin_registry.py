"""Microkernel Plugin Registry - Central registry for extensible providers."""
from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path


class PluginRegistry:
    """Microkernel registry for registering and resolving provider factories."""

    def __init__(self) -> None:
        self._factories: dict[str, dict[str, Callable[..., object]]] = {}

    def register(self, category: str, name: str, factory: Callable[..., object]) -> None:
        """Register a factory for a category/name pair."""
        if category not in self._factories:
            self._factories[category] = {}
        if name in self._factories[category]:
            raise ValueError(f"Factory already registered for {category}/{name}")
        self._factories[category][name] = factory

    def resolve(self, category: str, factory_name: str, **kwargs: object) -> object:
        """Resolve and instantiate a factory by category and name."""
        if category not in self._factories:
            raise KeyError(f"Category '{category}' not registered")
        if factory_name not in self._factories[category]:
            available = ", ".join(sorted(self._factories[category].keys()))
            msg = (
                f"Factory '{factory_name}' not found in category '{category}'. "
                f"Available: {available}"
            )
            raise KeyError(msg)
        return self._factories[category][factory_name](**kwargs)

    def list_registered(self, category: str) -> list[str]:
        """List all registered names for a category."""
        return sorted(self._factories.get(category, {}).keys())

    def discover_style_packs(
        self,
        public_dir: Path,
        env_var: str = "STORYFORGE_STYLE_PATHS",
    ) -> dict[str, Path]:
        """Discover style pack directories from public dir and env var paths.

        Private paths (from env var) override public paths by pack name if both exist.
        Non-existent paths are skipped gracefully.
        """
        packs: dict[str, Path] = {}

        # Scan public directory
        if public_dir.exists() and public_dir.is_dir():
            for item in public_dir.iterdir():
                if item.is_dir() and not item.name.startswith("."):
                    packs[item.name] = item

        # Scan additional paths from environment variable
        extra_paths_str = os.environ.get(env_var, "")
        if extra_paths_str:
            for path_str in extra_paths_str.split(os.pathsep):
                stripped = path_str.strip()
                if not stripped:
                    continue
                path = Path(stripped)
                if path.exists() and path.is_dir():
                    for item in path.iterdir():
                        if item.is_dir() and not item.name.startswith("."):
                            packs[item.name] = item  # Private overrides public

        return packs