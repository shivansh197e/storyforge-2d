"""Caching Retry LLM Proxy - Proxy Pattern with SHA-256 CAS Cache and Retry Logic."""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import time
from collections.abc import Callable
from pathlib import Path

from storyforge.domain.errors import StudioPluginError
from storyforge.domain.protocols import ILLMProvider


class CachingRetryLLMProxy(ILLMProvider):
    """Proxy wrapper for ILLMProvider with SHA-256 CAS caching and retry logic."""

    def __init__(
        self,
        inner: ILLMProvider,
        cache_dir: Path,
        max_retries: int = 3,
        base_delay_sec: float = 0.05,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._inner = inner
        self._cache_dir = cache_dir
        self._max_retries = max_retries
        self._base_delay_sec = base_delay_sec
        self._sleep_fn = sleep_fn

        self._cache_hits = 0
        self._cache_misses = 0
        self._retry_count = 0

        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def cache_hits(self) -> int:
        return self._cache_hits

    @property
    def cache_misses(self) -> int:
        return self._cache_misses

    @property
    def retry_count(self) -> int:
        return self._retry_count

    def _compute_cache_key(
        self, method_name: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> str:
        """Compute deterministic SHA-256 key from method name and arguments."""
        provider_name = type(self._inner).__name__
        key_data = json.dumps(
            {"provider": provider_name, "method": method_name, "args": args, "kwargs": kwargs},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        return hashlib.sha256(key_data.encode("utf-8")).hexdigest()

    def _get_cache_path(self, cache_key: str) -> Path:
        return self._cache_dir / f"{cache_key}.json"

    def _load_from_cache(self, cache_key: str) -> object | None:
        cache_path = self._get_cache_path(cache_key)
        if cache_path.exists():
            try:
                data: object = json.loads(cache_path.read_text(encoding="utf-8"))
                return data
            except (json.JSONDecodeError, OSError):
                return None
        return None

    def _save_to_cache(self, cache_key: str, value: object) -> None:
        cache_path = self._get_cache_path(cache_key)
        # Atomic write: write to temp file then os.replace
        tmp_name = f".{cache_key}.{os.getpid()}.tmp"
        tmp_path = self._cache_dir / tmp_name
        try:
            tmp_path.write_text(
                json.dumps(value, separators=(",", ":"), default=str), encoding="utf-8"
            )
            os.replace(tmp_path, cache_path)
        except OSError:
            with contextlib.suppress(OSError):
                tmp_path.unlink()

    def _call_with_retry(self, method_name: str, *args: object, **kwargs: object) -> object:
        """Call inner method with retry logic for retryable errors."""
        last_error: StudioPluginError | None = None

        for attempt in range(self._max_retries + 1):
            try:
                method = getattr(self._inner, method_name)
                return method(*args, **kwargs)
            except StudioPluginError as err:
                last_error = err
                if not err.retryable:
                    raise
                if attempt < self._max_retries:
                    self._retry_count += 1
                    delay = self._base_delay_sec * (2 ** attempt)
                    self._sleep_fn(delay)
                    continue
                raise
            except Exception as err:
                raise StudioPluginError(
                    f"Unexpected error in {method_name}: {err}",
                    provider=type(self._inner).__name__,
                    retryable=False,
                    details={"original_error": str(err)},
                ) from err

        if last_error:
            raise last_error
        raise StudioPluginError(
            f"Max retries exceeded for {method_name}",
            provider=type(self._inner).__name__,
            retryable=False,
        )

    def format_story_to_script(self, raw_story: str, *, target_minutes: int = 15) -> str:
        cache_key = self._compute_cache_key(
            "format_story_to_script", (raw_story,), {"target_minutes": target_minutes}
        )
        cached = self._load_from_cache(cache_key)
        if cached is not None:
            self._cache_hits += 1
            return str(cached)

        self._cache_misses += 1
        result = self._call_with_retry(
            "format_story_to_script", raw_story, target_minutes=target_minutes
        )
        self._save_to_cache(cache_key, result)
        return str(result)

    def compile_script_to_ir(
        self, approved_script: str, *, style_pack_id: str
    ) -> dict[str, object]:
        cache_key = self._compute_cache_key(
            "compile_script_to_ir", (approved_script,), {"style_pack_id": style_pack_id}
        )
        cached = self._load_from_cache(cache_key)
        if cached is not None:
            if isinstance(cached, dict):
                self._cache_hits += 1
                return cached
            # Corrupted/non-dict cache: treat as cache miss and recompute
            self._cache_misses += 1
        else:
            self._cache_misses += 1

        result = self._call_with_retry(
            "compile_script_to_ir", approved_script, style_pack_id=style_pack_id
        )
        if not isinstance(result, dict):
            raise StudioPluginError(
                f"Unexpected result type: expected dict, got {type(result).__name__}",
                provider=type(self._inner).__name__,
                retryable=False,
            )
        self._save_to_cache(cache_key, result)
        return result