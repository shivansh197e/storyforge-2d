"""Tests for CachingRetryLLMProxy - Basis Path Coverage."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from storyforge.domain.errors import ProviderAuthError, ProviderRateLimitError, StudioPluginError
from storyforge.domain.protocols import ILLMProvider
from storyforge.infrastructure.ai_proxy import CachingRetryLLMProxy


class MockLLMProvider(ILLMProvider):
    """Mock LLM provider for testing."""

    def __init__(self) -> None:
        self.call_count = 0
        self.last_method: str | None = None
        self.last_args: tuple[Any, ...] = ()
        self.last_kwargs: dict[str, Any] = {}
        self.format_story_to_script_result = "formatted script"
        self.compile_script_to_ir_result = {
            "episode_id": "ep1",
            "title": "Test",
            "style_pack_id": "pack1",
            "acts": [],
        }
        self.side_effect: Exception | None = None

    def format_story_to_script(self, raw_story: str, *, target_minutes: int = 15) -> str:
        self.call_count += 1
        self.last_method = "format_story_to_script"
        self.last_args = (raw_story,)
        self.last_kwargs = {"target_minutes": target_minutes}
        if self.side_effect:
            raise self.side_effect
        return self.format_story_to_script_result

    def compile_script_to_ir(
        self, approved_script: str, *, style_pack_id: str
    ) -> dict[str, object]:
        self.call_count += 1
        self.last_method = "compile_script_to_ir"
        self.last_args = (approved_script,)
        self.last_kwargs = {"style_pack_id": style_pack_id}
        if self.side_effect:
            raise self.side_effect
        return self.compile_script_to_ir_result


class TestCachingRetryLLMProxy:
    """Tests for CachingRetryLLMProxy."""

    def test_cache_miss_then_store_then_cache_hit(self, tmp_path: Path) -> None:
        """Cache miss -> store -> cache hit (inner called once)."""
        inner = MockLLMProvider()
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3)

        # First call - cache miss
        result1 = proxy.format_story_to_script("story 1", target_minutes=10)
        assert result1 == "formatted script"
        assert inner.call_count == 1
        assert proxy.cache_misses == 1
        assert proxy.cache_hits == 0

        # Second call with same args - cache hit
        result2 = proxy.format_story_to_script("story 1", target_minutes=10)
        assert result2 == "formatted script"
        assert inner.call_count == 1  # Inner not called again
        assert proxy.cache_misses == 1
        assert proxy.cache_hits == 1

    def test_different_args_produce_different_cache_entries(self, tmp_path: Path) -> None:
        """Different arguments produce different cache entries."""
        inner = MockLLMProvider()
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3)

        proxy.format_story_to_script("story 1", target_minutes=10)
        proxy.format_story_to_script("story 2", target_minutes=10)
        proxy.format_story_to_script("story 1", target_minutes=15)

        assert inner.call_count == 3
        assert proxy.cache_misses == 3
        assert proxy.cache_hits == 0

    def test_retryable_error_recovers_on_second_attempt(self, tmp_path: Path) -> None:
        """Retryable error (ProviderRateLimitError) recovers on 2nd attempt."""
        inner = MockLLMProvider()
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3, base_delay_sec=0.01)

        call_count = [0]

        def format_with_retry(raw_story: str, *, target_minutes: int = 15) -> str:
            call_count[0] += 1
            if call_count[0] == 1:
                raise ProviderRateLimitError("rate limited", provider="mock")
            return "formatted script"

        inner.format_story_to_script = format_with_retry  # type: ignore[method-assign]

        result = proxy.format_story_to_script("story", target_minutes=10)
        assert result == "formatted script"
        assert call_count[0] == 2
        assert proxy.retry_count == 1

    def test_retryable_error_exhausts_max_retries_and_raises(self, tmp_path: Path) -> None:
        """Retryable error exhausts max_retries and raises."""
        inner = MockLLMProvider()
        inner.side_effect = ProviderRateLimitError("rate limited", provider="mock")
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=2, base_delay_sec=0.01)

        with pytest.raises(ProviderRateLimitError):
            proxy.format_story_to_script("story", target_minutes=10)

        assert inner.call_count == 3  # Initial + 2 retries
        assert proxy.retry_count == 2
        assert proxy.cache_misses == 1

    def test_non_retryable_provider_auth_error_fails_fast(self, tmp_path: Path) -> None:
        """Non-retryable ProviderAuthError fails fast with 0 retries."""
        inner = MockLLMProvider()
        inner.side_effect = ProviderAuthError("invalid key", provider="mock")
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3, base_delay_sec=0.01)

        with pytest.raises(ProviderAuthError):
            proxy.format_story_to_script("story", target_minutes=10)

        assert inner.call_count == 1
        assert proxy.retry_count == 0
        assert proxy.cache_misses == 1

    def test_non_retryable_studio_plugin_error_fails_fast(self, tmp_path: Path) -> None:
        """Non-retryable StudioPluginError fails fast with 0 retries."""
        inner = MockLLMProvider()
        inner.side_effect = StudioPluginError("validation failed", provider="mock", retryable=False)
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3, base_delay_sec=0.01)

        with pytest.raises(StudioPluginError, match="validation failed"):
            proxy.format_story_to_script("story", target_minutes=10)

        assert inner.call_count == 1
        assert proxy.retry_count == 0

    def test_retryable_studio_plugin_error_retries(self, tmp_path: Path) -> None:
        """Retryable StudioPluginError retries up to max_retries."""
        inner = MockLLMProvider()
        inner.side_effect = StudioPluginError("timeout", provider="mock", retryable=True)
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=2, base_delay_sec=0.01)

        with pytest.raises(StudioPluginError, match="timeout"):
            proxy.format_story_to_script("story", target_minutes=10)

        assert inner.call_count == 3
        assert proxy.retry_count == 2

    def test_compile_script_to_ir_caching(self, tmp_path: Path) -> None:
        """compile_script_to_ir uses caching correctly."""
        inner = MockLLMProvider()
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3)

        result1 = proxy.compile_script_to_ir("script", style_pack_id="pack1")
        expected = {
            "episode_id": "ep1",
            "title": "Test",
            "style_pack_id": "pack1",
            "acts": [],
        }
        assert result1 == expected
        assert inner.call_count == 1

        result2 = proxy.compile_script_to_ir("script", style_pack_id="pack1")
        assert result2 == expected
        assert inner.call_count == 1
        assert proxy.cache_hits == 1

    def test_cache_persists_across_proxy_instances(self, tmp_path: Path) -> None:
        """Cache persists across proxy instances using same cache_dir."""
        inner1 = MockLLMProvider()
        proxy1 = CachingRetryLLMProxy(inner1, cache_dir=tmp_path, max_retries=3)
        proxy1.format_story_to_script("story", target_minutes=10)

        inner2 = MockLLMProvider()
        proxy2 = CachingRetryLLMProxy(inner2, cache_dir=tmp_path, max_retries=3)
        result = proxy2.format_story_to_script("story", target_minutes=10)

        assert result == "formatted script"
        assert inner2.call_count == 0
        assert proxy2.cache_hits == 1

    def test_stats_are_read_only_properties(self, tmp_path: Path) -> None:
        """Stats properties are read-only."""
        inner = MockLLMProvider()
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3)

        assert isinstance(proxy.cache_hits, int)
        assert isinstance(proxy.cache_misses, int)
        assert isinstance(proxy.retry_count, int)

    def test_sleep_fn_called_with_exponential_backoff(self, tmp_path: Path) -> None:
        """sleep_fn is called with exponential backoff delays."""
        inner = MockLLMProvider()
        sleep_calls: list[float] = []

        def mock_sleep(delay: float) -> None:
            sleep_calls.append(delay)

        inner.side_effect = ProviderRateLimitError("rate limited", provider="mock")
        proxy = CachingRetryLLMProxy(
            inner, cache_dir=tmp_path, max_retries=3, base_delay_sec=0.1, sleep_fn=mock_sleep
        )

        with pytest.raises(ProviderRateLimitError):
            proxy.format_story_to_script("story", target_minutes=10)

        # Delays: 0.1, 0.2, 0.4 (base * 2^attempt for attempt 0, 1, 2)
        assert sleep_calls == [0.1, 0.2, 0.4]

    def test_unexpected_exception_wrapped_as_non_retryable(self, tmp_path: Path) -> None:
        """Unexpected exceptions are wrapped as non-retryable StudioPluginError."""
        inner = MockLLMProvider()
        inner.side_effect = ValueError("unexpected")
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=1, base_delay_sec=0.01)

        with pytest.raises(StudioPluginError) as exc_info:
            proxy.format_story_to_script("story", target_minutes=10)

        assert exc_info.value.retryable is False
        assert "unexpected" in exc_info.value.message

    def test_max_retries_zero_means_no_retry(self, tmp_path: Path) -> None:
        """max_retries=0 means no retry attempts."""
        inner = MockLLMProvider()
        inner.side_effect = ProviderRateLimitError("rate limited", provider="mock")
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=0, base_delay_sec=0.01)

        with pytest.raises(ProviderRateLimitError):
            proxy.format_story_to_script("story", target_minutes=10)

        assert inner.call_count == 1
        assert proxy.retry_count == 0

    def test_corrupt_non_dict_cache_treated_as_miss_and_overwritten(self, tmp_path: Path) -> None:
        """Corrupt or non-dict cache file is treated as cache miss and overwritten."""
        inner = MockLLMProvider()
        proxy = CachingRetryLLMProxy(inner, cache_dir=tmp_path, max_retries=3)

        # Manually write a non-dict (string) cache file
        cache_key = proxy._compute_cache_key(
            "compile_script_to_ir", ("script",), {"style_pack_id": "pack1"}
        )
        cache_path = proxy._get_cache_path(cache_key)
        cache_path.write_text(json.dumps("not a dict"), encoding="utf-8")

        # Call should treat as miss and recompute
        result = proxy.compile_script_to_ir("script", style_pack_id="pack1")
        expected = {
            "episode_id": "ep1",
            "title": "Test",
            "style_pack_id": "pack1",
            "acts": [],
        }
        assert result == expected
        assert inner.call_count == 1
        assert proxy.cache_misses == 1
        assert proxy.cache_hits == 0

        # Verify cache now contains correct dict
        cached_data = json.loads(cache_path.read_text(encoding="utf-8"))
        assert isinstance(cached_data, dict)
        assert cached_data == expected

    def test_different_providers_sharing_cache_dir_do_not_collide(self, tmp_path: Path) -> None:
        """Two different provider classes sharing cache_dir do not collide."""
        class ProviderA(ILLMProvider):
            def format_story_to_script(self, raw_story: str, *, target_minutes: int = 15) -> str:
                return "provider A"

            def compile_script_to_ir(
                self, approved_script: str, *, style_pack_id: str
            ) -> dict[str, object]:
                return {"provider": "A"}

        class ProviderB(ILLMProvider):
            def format_story_to_script(self, raw_story: str, *, target_minutes: int = 15) -> str:
                return "provider B"

            def compile_script_to_ir(
                self, approved_script: str, *, style_pack_id: str
            ) -> dict[str, object]:
                return {"provider": "B"}

        inner_a = ProviderA()
        inner_b = ProviderB()
        proxy_a = CachingRetryLLMProxy(inner_a, cache_dir=tmp_path, max_retries=3)
        proxy_b = CachingRetryLLMProxy(inner_b, cache_dir=tmp_path, max_retries=3)

        # First calls - cache misses
        result_a1 = proxy_a.format_story_to_script("story", target_minutes=10)
        result_b1 = proxy_b.format_story_to_script("story", target_minutes=10)
        assert result_a1 == "provider A"
        assert result_b1 == "provider B"
        assert proxy_a.cache_misses == 1
        assert proxy_b.cache_misses == 1

        # Second calls - should be cache hits (separate keys)
        result_a2 = proxy_a.format_story_to_script("story", target_minutes=10)
        result_b2 = proxy_b.format_story_to_script("story", target_minutes=10)
        assert result_a2 == "provider A"
        assert result_b2 == "provider B"
        assert proxy_a.cache_hits == 1
        assert proxy_b.cache_hits == 1
        assert proxy_a.cache_misses == 1
        assert proxy_b.cache_misses == 1
