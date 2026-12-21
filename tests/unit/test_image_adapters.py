"""Offline tests for hosted and procedural image generation adapters."""
from __future__ import annotations

import base64
import json
from io import BytesIO
from pathlib import Path

import httpx
import pytest
from PIL import Image

from storyforge.domain.errors import ProviderAuthError, ProviderRateLimitError, StudioPluginError
from storyforge.domain.protocols import IImageGenStrategy
from storyforge.infrastructure.image_adapters import (
    GeminiSvgBackgroundAdapter,
    NanoBananaImageAdapter,
    ProceduralImageAdapter,
)


def _png_bytes(color: tuple[int, int, int, int] = (40, 120, 200, 255)) -> bytes:
    buffer = BytesIO()
    Image.new("RGBA", (12, 10), color).save(buffer, format="PNG")
    return buffer.getvalue()


def _image_response(
    image_bytes: bytes | None = None,
    *,
    status_code: int = 200,
    mime_type: str = "image/png",
) -> httpx.Response:
    data = base64.b64encode(image_bytes or _png_bytes()).decode("ascii")
    return httpx.Response(
        status_code,
        json={
            "candidates": [
                {
                    "content": {
                        "parts": [
                            {"text": "generated"},
                            {"inlineData": {"mimeType": mime_type, "data": data}},
                        ]
                    }
                }
            ]
        },
    )


def _adapter(
    handler: httpx.MockTransport | None = None,
) -> NanoBananaImageAdapter:
    transport = handler or httpx.MockTransport(lambda request: _image_response())
    return NanoBananaImageAdapter(
        api_key="test-key",
        client=httpx.Client(transport=transport),
    )


class TestNanoBananaImageAdapter:
    def test_missing_api_key_raises_auth_error(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.delenv("GEMINI_API_KEY", raising=False)
        with pytest.raises(ProviderAuthError, match="GEMINI_API_KEY"):
            NanoBananaImageAdapter()

    def test_text_to_pose_sheet_writes_pngs_and_sends_auth_header(
        self,
        tmp_path: Path,
    ) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _image_response(_png_bytes((30, 110, 190, 255)))

        transport = httpx.MockTransport(handler)
        adapter = _adapter(transport)
        output_dir = tmp_path / "poses"
        manifest = adapter.generate_pose_sheet(
            "A geometric paper character",
            poses=("idle", "wave"),
            output_dir=output_dir,
        )

        assert isinstance(adapter, IImageGenStrategy)
        assert manifest.character_id == "poses"
        assert set(manifest.pose_paths) == {"idle", "wave"}
        assert len(requests) == 2
        for pose, path in manifest.pose_paths.items():
            assert path == output_dir / f"{pose}.png"
            with Image.open(path) as image:
                assert image.format == "PNG"
                assert image.mode == "RGBA"
                assert image.size == (12, 10)
        assert requests[0].headers["x-goog-api-key"] == "test-key"
        assert requests[0].headers["Content-Type"] == "application/json"
        assert requests[0].url.path.endswith(
            "/models/gemini-nano-banana-3:generateContent"
        )
        payload = json.loads(requests[0].content)
        assert "idle" in payload["contents"][0]["parts"][0]["text"]

    def test_reference_restyle_sends_base64_inline_data(self, tmp_path: Path) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _image_response()

        adapter = _adapter(httpx.MockTransport(handler))
        reference_path = tmp_path / "reference.png"
        reference_path.write_bytes(b"generic-reference-image")
        manifest = adapter.generate_pose_sheet_from_reference(
            "Restyle as a clean 2D silhouette",
            reference_image_path=reference_path,
            poses=("idle",),
            output_dir=tmp_path / "styled",
        )

        assert manifest.pose_paths["idle"].is_file()
        payload = json.loads(requests[0].content)
        parts = payload["contents"][0]["parts"]
        assert parts[0]["text"].startswith("Restyle as a clean 2D silhouette")
        assert parts[1]["inlineData"] == {
            "mimeType": "image/png",
            "data": base64.b64encode(b"generic-reference-image").decode("ascii"),
        }

    @pytest.mark.parametrize(
        ("suffix", "expected_mime"),
        [
            (".jpg", "image/jpeg"),
            (".jpeg", "image/jpeg"),
            (".webp", "image/webp"),
        ],
    )
    def test_reference_mime_types(self, suffix: str, expected_mime: str) -> None:
        assert NanoBananaImageAdapter._mime_type(Path(f"reference{suffix}")) == expected_mime

    def test_generate_background_writes_png_and_includes_dimensions(
        self,
        tmp_path: Path,
    ) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _image_response()

        adapter = _adapter(httpx.MockTransport(handler))
        output_path = tmp_path / "nested" / "background.png"
        result = adapter.generate_background(
            "Layered paper hills",
            width=640,
            height=360,
            output_path=output_path,
        )

        assert result == output_path
        with Image.open(output_path) as image:
            assert image.format == "PNG"
            assert image.mode == "RGBA"
            assert image.size == (640, 360)
        payload = json.loads(requests[0].content)
        assert "640x360" in payload["contents"][0]["parts"][0]["text"]

    def test_non_png_pose_response_is_reencoded_as_png(self, tmp_path: Path) -> None:
        buffer = BytesIO()
        Image.new("RGB", (9, 7), (30, 100, 160)).save(buffer, format="JPEG")
        response = _image_response(buffer.getvalue(), mime_type="image/jpeg")
        adapter = _adapter(httpx.MockTransport(lambda request: response))

        manifest = adapter.generate_pose_sheet(
            "shape",
            poses=("idle",),
            output_dir=tmp_path / "poses",
        )

        with Image.open(manifest.pose_paths["idle"]) as image:
            assert image.format == "PNG"
            assert image.mode == "RGBA"
            assert image.size == (9, 7)

    def test_undecodable_image_bytes_raise_non_retryable_plugin_error(
        self,
        tmp_path: Path,
    ) -> None:
        response = _image_response(b"not-an-image")
        adapter = _adapter(httpx.MockTransport(lambda request: response))
        with pytest.raises(StudioPluginError, match="decodable image") as exc_info:
            adapter.generate_background("sky", output_path=tmp_path / "background.png")
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize("pose", ["../escape", "..\\escape", "/tmp/escape", ""])
    def test_pose_names_cannot_escape_output_directory(
        self,
        pose: str,
        tmp_path: Path,
    ) -> None:
        requests: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return _image_response()

        adapter = _adapter(httpx.MockTransport(handler))
        with pytest.raises(ValueError, match="Pose names"):
            adapter.generate_pose_sheet(
                "shape",
                poses=(pose,),
                output_dir=tmp_path / "poses",
            )
        assert requests == []
        assert not (tmp_path / "poses").exists()

    @pytest.mark.parametrize("status_code", [401, 403])
    def test_auth_http_errors(self, status_code: int, tmp_path: Path) -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(status_code, text="denied")
        )
        adapter = _adapter(transport)
        with pytest.raises(ProviderAuthError) as exc_info:
            adapter.generate_background("sky", output_path=tmp_path / "background.png")
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize("status_code", [429, 500, 503, 599])
    def test_rate_limit_and_server_errors(self, status_code: int, tmp_path: Path) -> None:
        transport = httpx.MockTransport(
            lambda request: httpx.Response(status_code, text="unavailable")
        )
        adapter = _adapter(transport)
        with pytest.raises(ProviderRateLimitError) as exc_info:
            adapter.generate_background("sky", output_path=tmp_path / "background.png")
        assert exc_info.value.retryable is True

    def test_other_http_error_is_non_retryable(self, tmp_path: Path) -> None:
        transport = httpx.MockTransport(lambda request: httpx.Response(400, text="bad request"))
        adapter = _adapter(transport)
        with pytest.raises(StudioPluginError) as exc_info:
            adapter.generate_background("sky", output_path=tmp_path / "background.png")
        assert exc_info.value.retryable is False
        assert "HTTP error 400" in exc_info.value.message

    def test_missing_inline_data_raises_non_retryable_plugin_error(
        self,
        tmp_path: Path,
    ) -> None:
        response = httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "no image"}]}}]},
        )
        adapter = _adapter(httpx.MockTransport(lambda request: response))
        with pytest.raises(StudioPluginError, match="inlineData") as exc_info:
            adapter.generate_pose_sheet(
                "shape",
                poses=("idle",),
                output_dir=tmp_path / "poses",
            )
        assert exc_info.value.retryable is False

    @pytest.mark.parametrize(
        "response_body",
        [
            {},
            {"candidates": []},
            {"candidates": [{"content": {"parts": {}}}]},
            {"candidates": [{"content": {"parts": [{"inlineData": {}}]}}]},
            {"candidates": [{"content": {"parts": [{"inlineData": {"data": "%%%"}}]}}]},
        ],
    )
    def test_malformed_image_payloads(
        self,
        response_body: dict[str, object],
        tmp_path: Path,
    ) -> None:
        response = httpx.Response(200, json=response_body)
        adapter = _adapter(httpx.MockTransport(lambda request: response))
        with pytest.raises(StudioPluginError) as exc_info:
            adapter.generate_background("sky", output_path=tmp_path / "background.png")
        assert exc_info.value.retryable is False

    def test_invalid_json_and_non_object_responses(self, tmp_path: Path) -> None:
        responses = iter(
            [
                httpx.Response(200, text="not-json"),
                httpx.Response(200, json=["not", "an", "object"]),
            ]
        )
        adapter = _adapter(httpx.MockTransport(lambda request: next(responses)))
        for _ in range(2):
            with pytest.raises(StudioPluginError) as exc_info:
                adapter.generate_background("sky", output_path=tmp_path / "background.png")
            assert exc_info.value.retryable is False

    def test_network_error_is_retryable(self, tmp_path: Path) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=request)

        adapter = _adapter(httpx.MockTransport(handler))
        with pytest.raises(StudioPluginError, match="network error") as exc_info:
            adapter.generate_background("sky", output_path=tmp_path / "background.png")
        assert exc_info.value.retryable is True

    def test_context_manager_closes_only_owned_client(self) -> None:
        external_client = httpx.Client(
            transport=httpx.MockTransport(lambda request: httpx.Response(200))
        )
        with NanoBananaImageAdapter(api_key="test-key", client=external_client):
            pass
        assert not external_client.is_closed
        external_client.close()

        owned = NanoBananaImageAdapter(api_key="test-key")
        with owned:
            pass
        assert owned._client is None

    def test_closed_client_raises_plugin_error_instead_of_assertion(
        self,
        tmp_path: Path,
    ) -> None:
        adapter = NanoBananaImageAdapter(api_key="test-key")
        adapter.close()

        with pytest.raises(StudioPluginError, match="HTTP client is closed") as exc_info:
            adapter.generate_background("sky", output_path=tmp_path / "background.png")
        assert exc_info.value.retryable is False


class TestProceduralImageAdapter:
    def test_generates_real_distinct_rgba_pose_pngs(self, tmp_path: Path) -> None:
        adapter = ProceduralImageAdapter()
        poses = ("idle", "wave", "wide", "jump")
        manifest = adapter.generate_pose_sheet(
            "Generic geometric character",
            poses=poses,
            output_dir=tmp_path / "poses",
        )

        assert isinstance(adapter, IImageGenStrategy)
        assert tuple(manifest.pose_paths) == poses
        assert manifest.metadata["backend"] == "procedural"
        pose_bytes: list[bytes] = []
        for pose in poses:
            path = manifest.pose_paths[pose]
            pose_bytes.append(path.read_bytes())
            with Image.open(path) as image:
                assert image.mode == "RGBA"
                assert image.size == (384, 512)
                assert image.getpixel((0, 0)) == (0, 0, 0, 0)
                assert image.getchannel("A").getextrema() == (0, 255)
        assert len(set(pose_bytes)) == len(poses)

    def test_pose_generation_is_deterministic(self, tmp_path: Path) -> None:
        adapter = ProceduralImageAdapter()
        first = adapter.generate_pose_sheet(
            "shape",
            poses=("idle", "wave"),
            output_dir=tmp_path / "first",
        )
        second = adapter.generate_pose_sheet(
            "shape",
            poses=("idle", "wave"),
            output_dir=tmp_path / "second",
        )
        for pose in ("idle", "wave"):
            assert first.pose_paths[pose].read_bytes() == second.pose_paths[pose].read_bytes()

    def test_generates_layered_rgba_background(self, tmp_path: Path) -> None:
        output_path = tmp_path / "nested" / "background.png"
        result = ProceduralImageAdapter().generate_background(
            "Soft layered landscape",
            width=320,
            height=180,
            output_path=output_path,
        )

        assert result == output_path
        with Image.open(output_path) as image:
            assert image.mode == "RGBA"
            assert image.size == (320, 180)
            assert image.getchannel("A").getextrema() == (255, 255)
            assert image.getpixel((0, 0)) != image.getpixel((0, 179))

    def test_procedural_pose_name_cannot_escape_output_directory(
        self,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(ValueError, match="Pose names"):
            ProceduralImageAdapter().generate_pose_sheet(
                "shape",
                poses=("../escape",),
                output_dir=tmp_path / "poses",
            )
        assert not (tmp_path / "escape.png").exists()

    @pytest.mark.parametrize(("width", "height"), [(0, 100), (100, 0), (-1, 100)])
    def test_invalid_background_dimensions(
        self,
        width: int,
        height: int,
        tmp_path: Path,
    ) -> None:
        with pytest.raises(ValueError, match="dimensions"):
            ProceduralImageAdapter().generate_background(
                "sky",
                width=width,
                height=height,
                output_path=tmp_path / "background.png",
            )


class TestGeminiSvgBackgroundAdapter:
    def test_generates_and_extracts_clean_svg_file(self, tmp_path: Path) -> None:
        requests: list[httpx.Request] = []
        svg_doc = (
            '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1920 1080" '
            'width="1920" height="1080"><rect width="1920" height="1080" fill="#112233"/></svg>'
        )

        def handler(request: httpx.Request) -> httpx.Response:
            requests.append(request)
            return httpx.Response(
                200,
                json={
                    "candidates": [
                        {"content": {"parts": [{"text": f"```svg\n{svg_doc}\n```"}]}}
                    ]
                },
            )

        with GeminiSvgBackgroundAdapter(
            api_key="test-key",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        ) as adapter:
            out_path = adapter.generate_background(
                "quiet courtyard",
                width=1920,
                height=1080,
                output_path=tmp_path / "assets" / "courtyard.png",
            )

        assert out_path == tmp_path / "assets" / "courtyard.svg"
        assert out_path.read_text(encoding="utf-8") == svg_doc
        payload = json.loads(requests[0].content)
        assert payload["generationConfig"] == {"temperature": 0.4, "maxOutputTokens": 16384}
        assert 'viewBox="0 0 1920 1080"' in payload["contents"][0]["parts"][0]["text"]

    @pytest.mark.parametrize(
        "malicious_svg",
        [
            "<svg><script>alert(1)</script></svg>",
            '<svg><a href="javascript:alert(1)"></a></svg>',
            "<svg><foreignObject></foreignObject></svg>",
        ],
    )
    def test_rejects_disallowed_svg_tokens(self, malicious_svg: str, tmp_path: Path) -> None:
        response = httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": malicious_svg}]}}]},
        )
        adapter = GeminiSvgBackgroundAdapter(
            api_key="test-key",
            client=httpx.Client(transport=httpx.MockTransport(lambda _r: response)),
        )
        with pytest.raises(StudioPluginError, match="disallowed") as exc_info:
            adapter.generate_background("park", output_path=tmp_path / "park.png")
        assert exc_info.value.retryable is False

    def test_missing_svg_raises_retryable_plugin_error(self, tmp_path: Path) -> None:
        response = httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": "plain text only"}]}}]},
        )
        adapter = GeminiSvgBackgroundAdapter(
            api_key="test-key",
            client=httpx.Client(transport=httpx.MockTransport(lambda _r: response)),
        )
        with pytest.raises(StudioPluginError, match=r"<svg>") as exc_info:
            adapter.generate_background("park", output_path=tmp_path / "park.png")
        assert exc_info.value.retryable is True

    def test_pose_sheet_delegates_to_procedural_adapter(self, tmp_path: Path) -> None:
        adapter = GeminiSvgBackgroundAdapter(
            api_key="test-key",
            client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(200))),
        )
        manifest = adapter.generate_pose_sheet(
            "hero",
            poses=("idle",),
            output_dir=tmp_path / "poses",
        )
        assert manifest.pose_paths["idle"].is_file()
