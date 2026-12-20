"""LLM Adapters - Adapter Pattern for Gemini and Nemotron providers."""
from __future__ import annotations

import json
import os
from typing import Any

import httpx

from storyforge.domain.errors import ProviderAuthError, ProviderRateLimitError, StudioPluginError
from storyforge.domain.ir import EpisodeIR
from storyforge.domain.protocols import ILLMProvider


class _BaseLLMAdapter(ILLMProvider):
    """Base class for LLM adapters with common HTTP handling."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        env_var: str,
        base_url: str,
        model: str,
        provider_name: str,
        client: httpx.Client | None = None,
    ) -> None:
        api_key = api_key or os.getenv(env_var, "")
        if not api_key or not api_key.strip():
            raise ProviderAuthError(
                f"API key not provided for {provider_name}. Set {env_var} or pass api_key.",
                provider=provider_name,
            )
        self._api_key: str = api_key
        self._base_url = base_url
        self._model = model
        self._provider_name = provider_name
        self._owns_client = client is None
        self._client: httpx.Client | None = client or httpx.Client(timeout=60.0)

    def _build_headers(self) -> dict[str, str]:
        """Build provider-specific authentication headers."""
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _make_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Make HTTP request with error mapping."""
        headers = self._build_headers()
        if self._client is None:
            raise StudioPluginError(
                "HTTP client is closed.", provider=self._provider_name, retryable=False
            )
        try:
            response = self._client.post(self._base_url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                raise StudioPluginError(
                    f"Unexpected response type: expected dict, got {type(data).__name__}",
                    provider=self._provider_name,
                    retryable=False,
                )
            return data
        except httpx.HTTPStatusError as err:
            status = err.response.status_code
            if status in (401, 403):
                raise ProviderAuthError(
                    f"Authentication failed: {err.response.text}",
                    provider=self._provider_name,
                ) from err
            if status in (429, 500, 502, 503, 504):
                raise ProviderRateLimitError(
                    f"Rate limit or server error: {err.response.text}",
                    provider=self._provider_name,
                ) from err
            raise StudioPluginError(
                f"HTTP error {status}: {err.response.text}",
                provider=self._provider_name,
                retryable=True,
            ) from err
        except httpx.HTTPError as err:
            raise StudioPluginError(
                f"Network error: {err}",
                provider=self._provider_name,
                retryable=True,
            ) from err
        except ValueError as err:
            # json.JSONDecodeError is a subclass of ValueError
            raise StudioPluginError(
                f"Invalid JSON HTTP response: {err}",
                provider=self._provider_name,
                retryable=False,
            ) from err

    def _extract_text(self, response: dict[str, Any]) -> str:
        """Extract text from provider response. Override in subclasses."""
        raise NotImplementedError

    def _strip_json_fences(self, text: str) -> str:
        """Strip optional ```json fences from text."""
        text = text.strip()
        if text.startswith("```json"):
            text = text[7:]
        elif text.startswith("```"):
            text = text[3:]
        if text.endswith("```"):
            text = text[:-3]
        return text.strip()

    def format_story_to_script(self, raw_story: str, *, target_minutes: int = 15) -> str:
        payload = self._build_format_payload(raw_story, target_minutes)
        response = self._make_request(payload)
        return self._extract_text(response)

    def compile_script_to_ir(
        self, approved_script: str, *, style_pack_id: str
    ) -> dict[str, object]:
        payload = self._build_compile_payload(approved_script, style_pack_id)
        response = self._make_request(payload)
        text = self._extract_text(response)
        text = self._strip_json_fences(text)
        try:
            data = self._parse_json(text)
        except json.JSONDecodeError as err:
            raise StudioPluginError(
                f"Invalid JSON response: {err}",
                provider=self._provider_name,
                retryable=False,
                details={"response_text": text},
            ) from err
        try:
            EpisodeIR.model_validate(data)
        except Exception as err:
            raise StudioPluginError(
                f"Invalid EpisodeIR schema: {err}",
                provider=self._provider_name,
                retryable=False,
                details={"response_text": text},
            ) from err
        return data

    def _build_compile_prompt(self, approved_script: str, style_pack_id: str) -> str:
        schema_json = json.dumps(EpisodeIR.model_json_schema())
        return (
            f"Compile the following approved script into a valid EpisodeIR JSON object "
            f"compatible with the style pack '{style_pack_id}'. "
            f"Output only valid JSON matching the EpisodeIR JSON Schema and semantic "
            f"constraints below. Do not include markdown fences or any explanatory text.\n\n"
            f"SEMANTIC_CONSTRAINTS:\n"
            f"- width must be 1920 and height must be 1080.\n"
            f"- camera.pan_x and camera.pan_y must be normalized floats in [-0.5, 0.5] "
            f"(not pixels).\n"
            f"- overlay.text max 200 chars; dialogue.text max 500 chars.\n"
            f"- total sum of all shot duration_sec must be between 5.0 and 1200.0 seconds.\n\n"
            f"EPISODE_IR_SCHEMA:\n{schema_json}\n\n"
            f"SCRIPT:\n{approved_script}"
        )

    def _build_format_payload(self, raw_story: str, target_minutes: int) -> dict[str, Any]:
        raise NotImplementedError

    def _build_compile_payload(self, approved_script: str, style_pack_id: str) -> dict[str, Any]:
        raise NotImplementedError

    def _parse_json(self, text: str) -> dict[str, object]:
        data = json.loads(text)
        if not isinstance(data, dict):
            raise StudioPluginError(
                f"Parsed JSON is not a dict: got {type(data).__name__}",
                provider=self._provider_name,
                retryable=False,
            )
        return data

    def close(self) -> None:
        """Close the underlying HTTP client if owned by this adapter."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> _BaseLLMAdapter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object | None,
    ) -> None:
        self.close()


class GeminiLLMAdapter(_BaseLLMAdapter):
    """Gemini LLM provider adapter."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "gemini-4-hydrogen",
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            env_var="GEMINI_API_KEY",
            base_url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            model=model,
            provider_name="gemini",
            client=client,
        )

    def _build_headers(self) -> dict[str, str]:
        """Build Gemini-specific headers (x-goog-api-key)."""
        return {
            "x-goog-api-key": self._api_key,
            "Content-Type": "application/json",
        }

    def _extract_text(self, response: dict[str, Any]) -> str:
        candidates = response.get("candidates", [])
        if not candidates:
            return ""
        candidate = candidates[0]
        if candidate.get("finishReason") == "MAX_TOKENS":
            raise StudioPluginError(
                "Gemini output was truncated by maxOutputTokens limit.",
                provider=self._provider_name,
                retryable=False,
            )
        content = candidate.get("content", {})
        parts = content.get("parts", [])
        return "".join(part.get("text", "") for part in parts)

    def _build_format_payload(self, raw_story: str, target_minutes: int) -> dict[str, Any]:
        prompt = (
            f"Format the following story into a structured script for a "
            f"{target_minutes}-minute episode. "
            f"Preserve 100% of the user's story beats, characters, and dialogue. "
            f"Output only the formatted script text.\n\n"
            f"STORY:\n{raw_story}"
        )
        return {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"temperature": 0.3, "maxOutputTokens": 65536},
        }

    def _build_compile_payload(self, approved_script: str, style_pack_id: str) -> dict[str, Any]:
        prompt = self._build_compile_prompt(approved_script, style_pack_id)
        return {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": 0.1,
                "maxOutputTokens": 65536,
                "responseMimeType": "application/json",
            },
        }


class NemotronLLMAdapter(_BaseLLMAdapter):
    """Nemotron (NVIDIA) LLM provider adapter."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "nvidia/nemotron-3-ultra-550b-a55b",
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            api_key=api_key,
            env_var="NVIDIA_API_KEY",
            base_url="https://integrate.api.nvidia.com/v1/chat/completions",
            model=model,
            provider_name="nemotron",
            client=client,
        )

    def _extract_text(self, response: dict[str, Any]) -> str:
        choices = response.get("choices", [])
        if not choices:
            return ""
        message = choices[0].get("message", {})
        content = message.get("content", "")
        if not isinstance(content, str):
            raise StudioPluginError(
                f"Unexpected content type: expected str, got {type(content).__name__}",
                provider=self._provider_name,
                retryable=False,
            )
        return content

    def _build_format_payload(self, raw_story: str, target_minutes: int) -> dict[str, Any]:
        prompt = (
            f"Format the following story into a structured script for a "
            f"{target_minutes}-minute episode. "
            f"Preserve 100% of the user's story beats, characters, and dialogue. "
            f"Output only the formatted script text.\n\n"
            f"STORY:\n{raw_story}"
        )
        return {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
            "max_tokens": 8192,
        }

    def _build_compile_payload(self, approved_script: str, style_pack_id: str) -> dict[str, Any]:
        prompt = self._build_compile_prompt(approved_script, style_pack_id)
        return {
            "model": self._model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 8192,
        }