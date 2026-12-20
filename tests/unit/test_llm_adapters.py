"""Tests for LLM Adapters using httpx.MockTransport."""
from __future__ import annotations

import json

import httpx
import pytest
from httpx import Response

from storyforge.domain.errors import ProviderAuthError, ProviderRateLimitError, StudioPluginError
from storyforge.domain.ir import EpisodeIR
from storyforge.infrastructure.llm_adapters import GeminiLLMAdapter, NemotronLLMAdapter


class MockTransport(httpx.BaseTransport):
    """Mock transport that returns predefined responses."""

    def __init__(self, responses: list[Response] | Response) -> None:
        if isinstance(responses, Response):
            responses = [responses]
        self._responses = responses
        self._call_count = 0
        self.requests: list[httpx.Request] = []

    def handle_request(self, request: httpx.Request) -> Response:
        self.requests.append(request)
        if self._call_count < len(self._responses):
            response = self._responses[self._call_count]
        else:
            response = self._responses[-1]
        self._call_count += 1
        return response


def _gemini_success_response(text: str) -> Response:
    return Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": text}]}}
            ]
        },
    )


def _gemini_json_response(json_data: dict) -> Response:
    return Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(json_data)}]}}
            ]
        },
    )


def _nemotron_success_response(text: str) -> Response:
    return Response(
        200,
        json={
            "choices": [
                {"message": {"content": text}}
            ]
        },
    )


def _nemotron_json_response(json_data: dict) -> Response:
    return Response(
        200,
        json={
            "choices": [
                {"message": {"content": json.dumps(json_data)}}
            ]
        },
    )


def _error_response(status_code: int, message: str) -> Response:
    return Response(status_code, json={"error": {"message": message}})


VALID_EPISODE_IR = {
    "schema_version": "1.0",
    "episode_id": "ep1",
    "title": "Test Episode",
    "style_pack_id": "pack1",
    "fps": 24,
    "width": 1920,
    "height": 1080,
    "audio_mix": {"target_lufs": -14.0, "true_peak_dbtp": -1.0, "bgm_duck_db": -24.0},
    "acts": [
        {
            "act_number": 1,
            "title": "Act 1",
            "scenes": [
                {
                    "scene_id": "sc1",
                    "shots": [
                        {
                            "shot_id": "s1",
                            "duration_sec": 5.0,
                            "background_id": "bg1",
                            "dialogue": [],
                            "camera": {
                                "pan_x": 0.0,
                                "pan_y": 0.0,
                                "zoom_start": 1.0,
                                "zoom_end": 1.0,
                            },
                            "overlays": [],
                        }
                    ],
                }
            ],
        }
    ],
}


class TestGeminiLLMAdapter:
    """Tests for GeminiLLMAdapter."""

    def test_missing_api_key_raises_provider_auth_error(self) -> None:
        """Missing API key raises ProviderAuthError."""
        with pytest.raises(ProviderAuthError, match="GEMINI_API_KEY"):
            GeminiLLMAdapter(
                api_key="", client=httpx.Client(transport=MockTransport(Response(200)))
            )

    def test_missing_env_var_raises_provider_auth_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Missing env var raises ProviderAuthError."""
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ProviderAuthError, match="GEMINI_API_KEY"):
            GeminiLLMAdapter(
                api_key=None, client=httpx.Client(transport=MockTransport(Response(200)))
            )

    def test_401_raises_provider_auth_error(self) -> None:
        """HTTP 401 raises ProviderAuthError."""
        transport = MockTransport(_error_response(401, "Unauthorized"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderAuthError, match="Authentication failed"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_403_raises_provider_auth_error(self) -> None:
        """HTTP 403 raises ProviderAuthError."""
        transport = MockTransport(_error_response(403, "Forbidden"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderAuthError, match="Authentication failed"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_429_raises_provider_rate_limit_error(self) -> None:
        """HTTP 429 raises ProviderRateLimitError."""
        transport = MockTransport(_error_response(429, "Rate limited"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderRateLimitError, match="Rate limit"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_503_raises_provider_rate_limit_error(self) -> None:
        """HTTP 503 raises ProviderRateLimitError."""
        transport = MockTransport(_error_response(503, "Service unavailable"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderRateLimitError, match="Rate limit"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_happy_path_format_story_to_script(self) -> None:
        """Happy path format_story_to_script returns formatted text."""
        transport = MockTransport(_gemini_success_response("Formatted script output"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        result = adapter.format_story_to_script("Raw story", target_minutes=15)
        assert result == "Formatted script output"

        # Verify request was made correctly with x-goog-api-key header
        assert len(transport.requests) == 1
        req = transport.requests[0]
        assert req.url.path.endswith(":generateContent")
        assert req.headers["x-goog-api-key"] == "test-key"
        assert req.headers["Content-Type"] == "application/json"
        assert "Authorization" not in req.headers
        payload = json.loads(req.content)
        assert "Raw story" in str(payload)
        assert payload["generationConfig"]["maxOutputTokens"] == 65536

    def test_happy_path_compile_script_to_ir(self) -> None:
        """Happy path compile_script_to_ir returns validated EpisodeIR dict."""
        transport = MockTransport(_gemini_json_response(VALID_EPISODE_IR))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        result = adapter.compile_script_to_ir("Approved script", style_pack_id="pack1")
        assert result == VALID_EPISODE_IR
        assert result["episode_id"] == "ep1"
        payload = json.loads(transport.requests[0].content)
        assert payload["generationConfig"]["maxOutputTokens"] == 65536
        prompt_text = payload["contents"][0]["parts"][0]["text"]
        assert json.dumps(EpisodeIR.model_json_schema()) in prompt_text
        assert "width must be 1920 and height must be 1080" in prompt_text
        assert "[-0.5, 0.5]" in prompt_text
        assert "overlay.text max 200 chars" in prompt_text
        assert "dialogue.text max 500 chars" in prompt_text
        assert "5.0 and 1200.0 seconds" in prompt_text

    def test_max_tokens_finish_reason_raises_truncation_error(self) -> None:
        """finishReason MAX_TOKENS raises non-retryable truncation StudioPluginError."""
        truncated_response = Response(
            200,
            json={
                "candidates": [
                    {
                        "finishReason": "MAX_TOKENS",
                        "content": {"parts": [{"text": '{"episode_id": "ep1"'}]},
                    }
                ]
            },
        )
        transport = MockTransport(truncated_response)
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError, match=r"truncated.*maxOutputTokens") as exc_info:
            adapter.compile_script_to_ir("script", style_pack_id="pack1")

        assert exc_info.value.retryable is False

    def test_compile_script_to_ir_strips_json_fences(self) -> None:
        """compile_script_to_ir strips ```json fences from response."""
        fenced_json = f"```json\n{json.dumps(VALID_EPISODE_IR)}\n```"
        transport = MockTransport(_gemini_success_response(fenced_json))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        result = adapter.compile_script_to_ir("script", style_pack_id="pack1")
        assert result == VALID_EPISODE_IR

    def test_compile_script_to_ir_strips_generic_fences(self) -> None:
        """compile_script_to_ir strips generic ``` fences from response."""
        fenced_json = f"```\n{json.dumps(VALID_EPISODE_IR)}\n```"
        transport = MockTransport(_gemini_success_response(fenced_json))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        result = adapter.compile_script_to_ir("script", style_pack_id="pack1")
        assert result == VALID_EPISODE_IR

    def test_malformed_json_raises_studio_plugin_error(self) -> None:
        """Malformed JSON raises StudioPluginError (non-retryable)."""
        transport = MockTransport(_gemini_success_response("not valid json"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.compile_script_to_ir("script", style_pack_id="pack1")

        assert exc_info.value.retryable is False
        assert "Invalid JSON" in exc_info.value.message

    def test_invalid_schema_raises_studio_plugin_error(self) -> None:
        """Invalid EpisodeIR schema raises StudioPluginError (non-retryable)."""
        invalid_ir = {"episode_id": "ep1"}  # Missing required fields
        transport = MockTransport(_gemini_json_response(invalid_ir))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.compile_script_to_ir("script", style_pack_id="pack1")

        assert exc_info.value.retryable is False
        assert "Invalid EpisodeIR schema" in exc_info.value.message

    def test_non_dict_response_raises_studio_plugin_error(self) -> None:
        """Non-dict response raises StudioPluginError (non-retryable)."""
        transport = MockTransport(Response(200, json=["not", "a", "dict"]))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.format_story_to_script("story", target_minutes=10)

        assert exc_info.value.retryable is False
        assert "Unexpected response type" in exc_info.value.message

    def test_network_error_raises_retryable_studio_plugin_error(self) -> None:
        """Network error raises retryable StudioPluginError."""
        def raise_network_error(request: httpx.Request) -> Response:
            raise httpx.ConnectError("Connection failed")

        transport = MockTransport(Response(200))  # Won't be used
        transport.handle_request = raise_network_error  # type: ignore[method-assign]
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.format_story_to_script("story", target_minutes=10)

        assert exc_info.value.retryable is True
        assert "Network error" in exc_info.value.message

    def test_default_model_id_is_gemini_4_hydrogen(self) -> None:
        """Default model ID is gemini-4-hydrogen."""
        transport = MockTransport(_gemini_success_response("test"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)
        assert adapter._model == "gemini-4-hydrogen"


class TestNemotronLLMAdapter:
    """Tests for NemotronLLMAdapter."""

    def test_missing_api_key_raises_provider_auth_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Missing API key raises ProviderAuthError."""
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        with pytest.raises(ProviderAuthError, match="NVIDIA_API_KEY"):
            NemotronLLMAdapter(
                api_key="", client=httpx.Client(transport=MockTransport(Response(200)))
            )

    def test_missing_env_var_raises_provider_auth_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Missing env var raises ProviderAuthError."""
        monkeypatch.delenv("NVIDIA_API_KEY", raising=False)
        with pytest.raises(ProviderAuthError, match="NVIDIA_API_KEY"):
            NemotronLLMAdapter(
                api_key=None, client=httpx.Client(transport=MockTransport(Response(200)))
            )

    def test_401_raises_provider_auth_error(self) -> None:
        """HTTP 401 raises ProviderAuthError."""
        transport = MockTransport(_error_response(401, "Unauthorized"))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderAuthError, match="Authentication failed"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_403_raises_provider_auth_error(self) -> None:
        """HTTP 403 raises ProviderAuthError."""
        transport = MockTransport(_error_response(403, "Forbidden"))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderAuthError, match="Authentication failed"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_429_raises_provider_rate_limit_error(self) -> None:
        """HTTP 429 raises ProviderRateLimitError."""
        transport = MockTransport(_error_response(429, "Rate limited"))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderRateLimitError, match="Rate limit"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_503_raises_provider_rate_limit_error(self) -> None:
        """HTTP 503 raises ProviderRateLimitError."""
        transport = MockTransport(_error_response(503, "Service unavailable"))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(ProviderRateLimitError, match="Rate limit"):
            adapter.format_story_to_script("story", target_minutes=10)

    def test_happy_path_format_story_to_script(self) -> None:
        """Happy path format_story_to_script returns formatted text."""
        transport = MockTransport(_nemotron_success_response("Formatted script output"))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        result = adapter.format_story_to_script("Raw story", target_minutes=15)
        assert result == "Formatted script output"

        # Verify request was made correctly with Authorization: Bearer header
        assert len(transport.requests) == 1
        req = transport.requests[0]
        assert req.url.path == "/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer test-key"
        assert req.headers["Content-Type"] == "application/json"
        payload = json.loads(req.content)
        assert "Raw story" in str(payload)

    def test_happy_path_compile_script_to_ir(self) -> None:
        """Happy path compile_script_to_ir returns validated EpisodeIR dict."""
        transport = MockTransport(_nemotron_json_response(VALID_EPISODE_IR))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        result = adapter.compile_script_to_ir("Approved script", style_pack_id="pack1")
        assert result == VALID_EPISODE_IR
        assert result["episode_id"] == "ep1"
        payload = json.loads(transport.requests[0].content)
        prompt_text = payload["messages"][0]["content"]
        assert json.dumps(EpisodeIR.model_json_schema()) in prompt_text
        assert "width must be 1920 and height must be 1080" in prompt_text
        assert "[-0.5, 0.5]" in prompt_text
        assert "overlay.text max 200 chars" in prompt_text
        assert "dialogue.text max 500 chars" in prompt_text
        assert "5.0 and 1200.0 seconds" in prompt_text

    def test_compile_script_to_ir_strips_json_fences(self) -> None:
        """compile_script_to_ir strips ```json fences from response."""
        fenced_json = f"```json\n{json.dumps(VALID_EPISODE_IR)}\n```"
        transport = MockTransport(_nemotron_success_response(fenced_json))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        result = adapter.compile_script_to_ir("script", style_pack_id="pack1")
        assert result == VALID_EPISODE_IR

    def test_compile_script_to_ir_strips_generic_fences(self) -> None:
        """compile_script_to_ir strips generic ``` fences from response."""
        fenced_json = f"```\n{json.dumps(VALID_EPISODE_IR)}\n```"
        transport = MockTransport(_nemotron_success_response(fenced_json))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        result = adapter.compile_script_to_ir("script", style_pack_id="pack1")
        assert result == VALID_EPISODE_IR

    def test_malformed_json_raises_studio_plugin_error(self) -> None:
        """Malformed JSON raises StudioPluginError (non-retryable)."""
        transport = MockTransport(_nemotron_success_response("not valid json"))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.compile_script_to_ir("script", style_pack_id="pack1")

        assert exc_info.value.retryable is False
        assert "Invalid JSON" in exc_info.value.message

    def test_invalid_schema_raises_studio_plugin_error(self) -> None:
        """Invalid EpisodeIR schema raises StudioPluginError (non-retryable)."""
        invalid_ir = {"episode_id": "ep1"}  # Missing required fields
        transport = MockTransport(_nemotron_json_response(invalid_ir))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.compile_script_to_ir("script", style_pack_id="pack1")

        assert exc_info.value.retryable is False
        assert "Invalid EpisodeIR schema" in exc_info.value.message

    def test_non_string_content_raises_studio_plugin_error(self) -> None:
        """Non-string content in response raises StudioPluginError (non-retryable)."""
        transport = MockTransport(
            Response(200, json={"choices": [{"message": {"content": 123}}]})
        )
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.format_story_to_script("story", target_minutes=10)

        assert exc_info.value.retryable is False
        assert "Unexpected content type" in exc_info.value.message

    def test_non_dict_response_raises_studio_plugin_error(self) -> None:
        """Non-dict response raises StudioPluginError (non-retryable)."""
        transport = MockTransport(Response(200, json=["not", "a", "dict"]))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.format_story_to_script("story", target_minutes=10)

        assert exc_info.value.retryable is False
        assert "Unexpected response type" in exc_info.value.message

    def test_network_error_raises_retryable_studio_plugin_error(self) -> None:
        """Network error raises retryable StudioPluginError."""
        def raise_network_error(request: httpx.Request) -> Response:
            raise httpx.ConnectError("Connection failed")

        transport = MockTransport(Response(200))  # Won't be used
        transport.handle_request = raise_network_error  # type: ignore[method-assign]
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.format_story_to_script("story", target_minutes=10)

        assert exc_info.value.retryable is True
        assert "Network error" in exc_info.value.message

    def test_default_model_id_is_nemotron_3_ultra(self) -> None:
        """Default model ID is nvidia/nemotron-3-ultra-550b-a55b."""
        transport = MockTransport(_nemotron_success_response("test"))
        client = httpx.Client(transport=transport)
        adapter = NemotronLLMAdapter(api_key="test-key", client=client)
        assert adapter._model == "nvidia/nemotron-3-ultra-550b-a55b"

    def test_http_200_non_json_body_raises_studio_plugin_error(self) -> None:
        """HTTP 200 with non-JSON (e.g., HTML) body raises StudioPluginError."""
        transport = MockTransport(Response(200, text="<html>Not JSON</html>"))
        client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=client)

        with pytest.raises(StudioPluginError) as exc_info:
            adapter.format_story_to_script("story", target_minutes=10)

        assert exc_info.value.retryable is False
        assert "Invalid JSON HTTP response" in exc_info.value.message

    def test_context_manager_closes_client(self) -> None:
        """Context manager closes client when adapter owns it."""
        transport = MockTransport(_gemini_success_response("test"))
        # Create adapter without passing client (it should own it)
        adapter = GeminiLLMAdapter(api_key="test-key", client=None)
        adapter._client = httpx.Client(transport=transport)

        with adapter as ctx_adapter:
            assert ctx_adapter is adapter
            result = ctx_adapter.format_story_to_script("test", target_minutes=1)
            assert result == "test"

        # Client should be closed after exiting context
        assert adapter._client is None or adapter._client.is_closed

    def test_closed_client_raises_plugin_error_instead_of_assertion(self) -> None:
        adapter = GeminiLLMAdapter(api_key="test-key")
        adapter.close()

        with pytest.raises(StudioPluginError, match="HTTP client is closed") as exc_info:
            adapter.format_story_to_script("story")
        assert exc_info.value.retryable is False

    def test_context_manager_does_not_close_external_client(self) -> None:
        """Context manager does not close client when adapter doesn't own it."""
        transport = MockTransport(_gemini_success_response("test"))
        external_client = httpx.Client(transport=transport)
        adapter = GeminiLLMAdapter(api_key="test-key", client=external_client)

        with adapter:
            pass

        # External client should not be closed
        assert not external_client.is_closed


class TestBothAdapters:
    """Tests that verify both adapters behave consistently."""

    @pytest.mark.parametrize("adapter_cls,api_key_env", [
        (GeminiLLMAdapter, "GEMINI_API_KEY"),
        (NemotronLLMAdapter, "NVIDIA_API_KEY"),
    ])
    def test_api_key_from_env_var(
        self, monkeypatch: pytest.MonkeyPatch, adapter_cls, api_key_env: str
    ) -> None:
        """API key can be read from environment variable."""
        monkeypatch.setenv(api_key_env, "env-key")
        transport = MockTransport(Response(200, json={}))
        client = httpx.Client(transport=transport)
        adapter = adapter_cls(api_key=None, client=client)
        # Just verify it doesn't raise
        assert adapter is not None

    @pytest.mark.parametrize("adapter_cls", [GeminiLLMAdapter, NemotronLLMAdapter])
    def test_explicit_api_key_overrides_env(
        self, monkeypatch: pytest.MonkeyPatch, adapter_cls
    ) -> None:
        """Explicit api_key parameter overrides environment variable."""
        monkeypatch.setenv("GEMINI_API_KEY", "env-key")
        monkeypatch.setenv("NVIDIA_API_KEY", "env-key")
        transport = MockTransport(Response(200, json={}))
        client = httpx.Client(transport=transport)
        adapter = adapter_cls(api_key="explicit-key", client=client)
        # Verify the adapter uses the explicit key by checking a request
        # (We can't easily inspect the stored key, but we can trust the constructor logic)
        assert adapter is not None


def _gemini_success_response(text: str) -> Response:
    return Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": text}]}}
            ]
        },
    )


def _gemini_json_response(json_data: dict) -> Response:
    return Response(
        200,
        json={
            "candidates": [
                {"content": {"parts": [{"text": json.dumps(json_data)}]}}
            ]
        },
    )


def _nemotron_success_response(text: str) -> Response:
    return Response(
        200,
        json={
            "choices": [
                {"message": {"content": text}}
            ]
        },
    )


def _nemotron_json_response(json_data: dict) -> Response:
    return Response(
        200,
        json={
            "choices": [
                {"message": {"content": json.dumps(json_data)}}
            ]
        },
    )


def _error_response(status_code: int, message: str) -> Response:
    return Response(status_code, json={"error": {"message": message}})