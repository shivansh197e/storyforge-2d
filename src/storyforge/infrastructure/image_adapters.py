"""Image generation adapters for hosted Gemini and offline procedural output."""
from __future__ import annotations

import base64
import binascii
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Any

import httpx
from PIL import Image, ImageDraw

from storyforge.domain.errors import ProviderAuthError, ProviderRateLimitError, StudioPluginError
from storyforge.domain.protocols import CharacterRigManifest, IImageGenStrategy


def _validate_pose_name(pose: str) -> None:
    path = Path(pose)
    if not pose or pose in {".", ".."} or "\\" in pose or path.name != pose or path.drive:
        raise ValueError("Pose names must be non-empty filenames without path components.")


class NanoBananaImageAdapter(IImageGenStrategy):
    """Generate 2D assets through Gemini's image generation REST API."""

    _PROVIDER = "nano_banana"

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "gemini-nano-banana-3",
        env_var: str = "GEMINI_API_KEY",
        client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv(env_var) or ""
        if not resolved_key.strip():
            raise ProviderAuthError(
                f"API key not provided for Gemini image generation. Set {env_var} or pass api_key.",
                provider=self._PROVIDER,
            )
        self._api_key = resolved_key
        self._model = model
        self._base_url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        self._owns_client = client is None
        self._client: httpx.Client | None = client or httpx.Client(timeout=60.0)

    def generate_pose_sheet(
        self,
        prompt: str,
        *,
        poses: tuple[str, ...],
        output_dir: Path,
    ) -> CharacterRigManifest:
        """Generate one transparent-friendly 2D PNG for each requested pose."""
        return self.generate_pose_sheet_from_reference(
            prompt,
            poses=poses,
            output_dir=output_dir,
        )

    def generate_pose_sheet_from_reference(
        self,
        prompt: str,
        reference_image_path: Path | None = None,
        *,
        poses: tuple[str, ...],
        output_dir: Path,
    ) -> CharacterRigManifest:
        """Generate pose PNGs, optionally restyling an encoded reference image."""
        for pose in poses:
            _validate_pose_name(pose)
        output_dir.mkdir(parents=True, exist_ok=True)
        pose_paths: dict[str, Path] = {}
        for pose in poses:
            payload = self._build_payload(prompt, pose, reference_image_path)
            response = self._make_request(payload)
            image_bytes = self._extract_image_bytes(response)
            output_path = output_dir / f"{pose}.png"
            self._write_png(image_bytes, output_path)
            pose_paths[pose] = output_path

        return CharacterRigManifest(
            character_id=output_dir.name or "character",
            pose_paths=pose_paths,
            metadata={"model": self._model, "prompt": prompt},
        )

    def generate_background(
        self,
        prompt: str,
        *,
        width: int = 2400,
        height: int = 1350,
        output_path: Path,
    ) -> Path:
        """Generate and save a background PNG at the requested aspect ratio."""
        background_prompt = (
            f"{prompt}\nCreate a clean 2D background at {width}x{height} pixels, "
            "without characters or text."
        )
        payload = self._build_payload(background_prompt, None, None)
        response = self._make_request(payload)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image_bytes = self._extract_image_bytes(response)
        self._write_png(image_bytes, output_path, size=(width, height))
        return output_path

    def _write_png(
        self,
        image_bytes: bytes,
        output_path: Path,
        *,
        size: tuple[int, int] | None = None,
    ) -> None:
        try:
            with Image.open(BytesIO(image_bytes)) as source:
                image = source.convert("RGBA")
        except (OSError, ValueError) as err:
            raise StudioPluginError(
                "Image generation response did not contain a decodable image.",
                provider=self._PROVIDER,
                retryable=False,
            ) from err
        if size is not None:
            image = image.resize(size, Image.Resampling.LANCZOS)
        image.save(output_path, format="PNG")

    def _build_payload(
        self,
        prompt: str,
        pose: str | None,
        reference_image_path: Path | None,
    ) -> dict[str, Any]:
        pose_instruction = ""
        if pose:
            pose_instruction = f"\nDraw only the '{pose}' pose on a transparent background."
        parts: list[dict[str, Any]] = [{"text": f"{prompt}{pose_instruction}"}]
        if reference_image_path is not None:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": self._mime_type(reference_image_path),
                        "data": base64.b64encode(reference_image_path.read_bytes()).decode("ascii"),
                    }
                }
            )
        return {
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
        }

    @staticmethod
    def _mime_type(image_path: Path) -> str:
        return {
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(image_path.suffix.lower(), "image/png")

    def _make_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            raise StudioPluginError(
                "HTTP client is closed.", provider=self._PROVIDER, retryable=False
            )
        try:
            response = self._client.post(
                self._base_url,
                json=payload,
                headers={
                    "x-goog-api-key": self._api_key,
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as err:
            raise self._http_error(err) from err
        except httpx.HTTPError as err:
            raise StudioPluginError(
                f"Image generation network error: {err}",
                provider=self._PROVIDER,
                retryable=True,
            ) from err
        except ValueError as err:
            raise StudioPluginError(
                f"Invalid JSON image generation response: {err}",
                provider=self._PROVIDER,
                retryable=False,
            ) from err

        if not isinstance(data, dict):
            raise StudioPluginError(
                "Invalid image generation response: expected a JSON object.",
                provider=self._PROVIDER,
                retryable=False,
            )
        return data

    def _http_error(self, error: httpx.HTTPStatusError) -> StudioPluginError:
        status = error.response.status_code
        if status in (401, 403):
            return ProviderAuthError(
                f"Image generation authentication failed: {error.response.text}",
                provider=self._PROVIDER,
            )
        if status == 429 or 500 <= status <= 599:
            return ProviderRateLimitError(
                f"Image generation rate limit or server error: {error.response.text}",
                provider=self._PROVIDER,
            )
        return StudioPluginError(
            f"Image generation HTTP error {status}: {error.response.text}",
            provider=self._PROVIDER,
            retryable=False,
        )

    def _extract_image_bytes(self, response: dict[str, Any]) -> bytes:
        for part in self._response_parts(response):
            inline_data = part.get("inlineData")
            if isinstance(inline_data, dict):
                return self._decode_inline_data(inline_data)
        raise StudioPluginError(
            "Image generation response did not contain inlineData image bytes.",
            provider=self._PROVIDER,
            retryable=False,
        )

    def _response_parts(self, response: dict[str, Any]) -> list[dict[str, Any]]:
        try:
            candidates = response["candidates"]
            parts = candidates[0]["content"]["parts"]
        except (KeyError, IndexError, TypeError) as err:
            raise self._malformed_response("Missing candidates[0].content.parts.") from err
        if not isinstance(parts, list):
            raise self._malformed_response("Response parts must be a list.")
        return [part for part in parts if isinstance(part, dict)]

    def _decode_inline_data(self, inline_data: dict[str, Any]) -> bytes:
        encoded = inline_data.get("data")
        if not isinstance(encoded, str) or not encoded:
            raise self._malformed_response("inlineData.data is missing or empty.")
        try:
            decoded = base64.b64decode(encoded, validate=True)
        except (binascii.Error, ValueError) as err:
            raise self._malformed_response("inlineData.data is not valid base64.") from err
        if not decoded:
            raise self._malformed_response("Decoded image data is empty.")
        return decoded

    def _malformed_response(self, message: str) -> StudioPluginError:
        return StudioPluginError(message, provider=self._PROVIDER, retryable=False)

    def close(self) -> None:
        """Close the HTTP client only when this adapter owns it."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> NanoBananaImageAdapter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object | None,
    ) -> None:
        self.close()


class GeminiSvgBackgroundAdapter(IImageGenStrategy):
    """Generate layered 2D flat-vector SVG backgrounds via Gemini text models."""

    _PROVIDER = "gemini_svg"
    _SVG_PATTERN = re.compile(r"<svg\b[^>]*>.*?</svg>", re.IGNORECASE | re.DOTALL)
    _DISALLOWED_TOKENS = ("<script", "javascript:", "foreignobject")

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str = "gemini-helium",
        env_var: str = "GEMINI_API_KEY",
        client: httpx.Client | None = None,
    ) -> None:
        resolved_key = api_key or os.getenv(env_var) or ""
        if not resolved_key.strip():
            raise ProviderAuthError(
                f"API key not provided for Gemini SVG generation. Set {env_var} or pass api_key.",
                provider=self._PROVIDER,
            )
        self._api_key = resolved_key
        self._model = model
        self._base_url = (
            "https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent"
        )
        self._owns_client = client is None
        self._client: httpx.Client | None = client or httpx.Client(timeout=90.0)

    def generate_pose_sheet(
        self,
        prompt: str,
        *,
        poses: tuple[str, ...],
        output_dir: Path,
    ) -> CharacterRigManifest:
        """Delegate character pose generation to the offline procedural adapter."""
        return ProceduralImageAdapter().generate_pose_sheet(
            prompt,
            poses=poses,
            output_dir=output_dir,
        )

    def generate_background(
        self,
        prompt: str,
        *,
        width: int = 1920,
        height: int = 1080,
        output_path: Path,
    ) -> Path:
        """Generate a clean SVG background and save it beside output_path as .svg."""
        svg_prompt = (
            f"Create a rich, layered 2D flat-vector cartoon background SVG for: {prompt}\n"
            f'The root tag must use exact attributes: xmlns="http://www.w3.org/2000/svg" '
            f'viewBox="0 0 {width} {height}" width="{width}" height="{height}".\n'
            "Use clean geometric shapes, gradients, lighting, and scenery matching the prompt. "
            "No <script>, no external <image> links, no <text>, and no markdown fences."
        )
        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": svg_prompt}]}],
            "generationConfig": {"temperature": 0.4, "maxOutputTokens": 16384},
        }
        response = self._make_request(payload)
        svg = self._extract_svg(response)
        svg_path = output_path.with_suffix(".svg")
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg, encoding="utf-8")
        return svg_path

    def _make_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._client is None:
            raise StudioPluginError(
                "HTTP client is closed.", provider=self._PROVIDER, retryable=False
            )
        try:
            response = self._client.post(
                self._base_url,
                json=payload,
                headers={
                    "x-goog-api-key": self._api_key,
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPStatusError as err:
            raise self._http_error(err) from err
        except httpx.HTTPError as err:
            raise StudioPluginError(
                f"Gemini SVG network error: {err}",
                provider=self._PROVIDER,
                retryable=True,
            ) from err
        except ValueError as err:
            raise StudioPluginError(
                f"Invalid JSON Gemini SVG response: {err}",
                provider=self._PROVIDER,
                retryable=False,
            ) from err
        if not isinstance(data, dict):
            raise StudioPluginError(
                "Invalid Gemini SVG response: expected a JSON object.",
                provider=self._PROVIDER,
                retryable=False,
            )
        return data

    def _http_error(self, error: httpx.HTTPStatusError) -> StudioPluginError:
        status = error.response.status_code
        if status in (401, 403):
            return ProviderAuthError(
                f"Gemini SVG authentication failed: {error.response.text}",
                provider=self._PROVIDER,
            )
        if status == 429 or 500 <= status <= 599:
            return ProviderRateLimitError(
                f"Gemini SVG rate limit or server error: {error.response.text}",
                provider=self._PROVIDER,
            )
        return StudioPluginError(
            f"Gemini SVG HTTP error {status}: {error.response.text}",
            provider=self._PROVIDER,
            retryable=False,
        )

    def _extract_svg(self, response: dict[str, Any]) -> str:
        candidates = response.get("candidates")
        parts: list[Any] = []
        if isinstance(candidates, list) and candidates and isinstance(candidates[0], dict):
            content = candidates[0].get("content")
            if isinstance(content, dict) and isinstance(content.get("parts"), list):
                parts = content["parts"]
        text = "".join(
            part.get("text", "")
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
        match = self._SVG_PATTERN.search(text)
        if match is None:
            raise StudioPluginError(
                "Gemini SVG response did not contain a valid <svg>...</svg> document.",
                provider=self._PROVIDER,
                retryable=True,
            )
        svg = match.group(0)
        lowered = svg.lower()
        if any(token in lowered for token in self._DISALLOWED_TOKENS):
            raise StudioPluginError(
                "Generated SVG contains disallowed executable or foreign content.",
                provider=self._PROVIDER,
                retryable=False,
            )
        return svg

    def close(self) -> None:
        """Close the HTTP client only when this adapter owns it."""
        if self._owns_client and self._client is not None:
            self._client.close()
            self._client = None

    def __enter__(self) -> GeminiSvgBackgroundAdapter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: object | None,
    ) -> None:
        self.close()


class ProceduralImageAdapter(IImageGenStrategy):
    """Deterministic, zero-API generator for demos, offline use, and tests."""

    _POSE_WIDTH = 384
    _POSE_HEIGHT = 512
    _COLORS = (
        (64, 132, 190, 255),
        (215, 105, 85, 255),
        (80, 155, 110, 255),
        (145, 105, 180, 255),
        (220, 160, 65, 255),
        (70, 155, 165, 255),
    )

    def generate_pose_sheet(
        self,
        prompt: str,
        *,
        poses: tuple[str, ...],
        output_dir: Path,
    ) -> CharacterRigManifest:
        """Draw distinct solid silhouettes on transparent RGBA canvases."""
        for pose in poses:
            _validate_pose_name(pose)
        output_dir.mkdir(parents=True, exist_ok=True)
        pose_paths: dict[str, Path] = {}
        for index, pose in enumerate(poses):
            image = Image.new("RGBA", (self._POSE_WIDTH, self._POSE_HEIGHT), (0, 0, 0, 0))
            self._draw_pose(image, index)
            output_path = output_dir / f"{pose}.png"
            image.save(output_path, format="PNG")
            pose_paths[pose] = output_path

        return CharacterRigManifest(
            character_id=output_dir.name or "character",
            pose_paths=pose_paths,
            metadata={"backend": "procedural", "prompt": prompt},
        )

    def generate_background(
        self,
        prompt: str,
        *,
        width: int = 2400,
        height: int = 1350,
        output_path: Path,
    ) -> Path:
        """Draw a deterministic layered sky, distant hills, and ground."""
        if width < 1 or height < 1:
            raise ValueError("Background dimensions must be positive.")
        image = Image.new("RGBA", (width, height), (0, 0, 0, 255))
        draw = ImageDraw.Draw(image)
        horizon = max(1, height * 2 // 3)
        self._draw_sky(draw, width, height, horizon)
        draw.polygon(
            [
                (0, horizon),
                (width // 4, horizon // 2),
                (width // 2, horizon),
                (width * 3 // 4, horizon // 3),
                (width, horizon),
            ],
            fill=(112, 157, 151, 255),
        )
        draw.rectangle((0, horizon, width, height), fill=(105, 157, 91, 255))
        draw.rectangle(
            (0, horizon, width, horizon + max(1, height // 45)),
            fill=(70, 125, 75, 255),
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path, format="PNG")
        return output_path

    @staticmethod
    def _draw_sky(draw: ImageDraw.ImageDraw, width: int, height: int, horizon: int) -> None:
        for y in range(horizon):
            ratio = y / max(1, horizon - 1)
            color = (
                round(105 + 70 * ratio),
                round(180 + 45 * ratio),
                round(225 + 20 * ratio),
                255,
            )
            draw.line((0, y, width, y), fill=color)
        radius = max(2, min(width, height) // 10)
        sun_x = width * 4 // 5
        sun_y = max(radius, horizon // 4)
        draw.ellipse(
            (sun_x - radius, sun_y - radius, sun_x + radius, sun_y + radius),
            fill=(255, 225, 135, 255),
        )

    def _draw_pose(self, image: Image.Image, index: int) -> None:
        draw = ImageDraw.Draw(image)
        color = self._COLORS[index % len(self._COLORS)]
        center_x = self._POSE_WIDTH // 2
        draw.ellipse((center_x - 62, 65, center_x + 62, 189), fill=color)
        draw.rounded_rectangle((center_x - 72, 180, center_x + 72, 345), radius=35, fill=color)
        self._draw_arms(draw, center_x, index % 4, color)
        leg_spread = 28 + (index % 3) * 22
        draw.line((center_x - 35, 325, center_x - leg_spread, 460), fill=color, width=42)
        draw.line((center_x + 35, 325, center_x + leg_spread, 460), fill=color, width=42)

    @staticmethod
    def _draw_arms(
        draw: ImageDraw.ImageDraw,
        center_x: int,
        variant: int,
        color: tuple[int, int, int, int],
    ) -> None:
        arm_points = (
            ((center_x - 65, 220, center_x - 115, 330),
             (center_x + 65, 220, center_x + 115, 330)),
            ((center_x - 65, 220, center_x - 130, 115),
             (center_x + 65, 220, center_x + 115, 330)),
            ((center_x - 65, 220, center_x - 155, 220),
             (center_x + 65, 220, center_x + 155, 220)),
            ((center_x - 65, 220, center_x - 125, 105),
             (center_x + 65, 220, center_x + 125, 105)),
        )
        for points in arm_points[variant]:
            draw.line(points, fill=color, width=38)
