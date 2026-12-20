# Changelog

All notable changes to StoryForge 2D are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.2.2] - 2026-12-21

### Fixed
- Surfaced specific `run_validation_chain` error messages in `StoryPipeline.compile_to_ir` `ValidationError` (`EpisodeIR validation failed: <error_msg>` when non-empty).
- Added explicit semantic validator constraints (`width=1920`/`height=1080`, normalized `camera.pan_x`/`camera.pan_y` in `[-0.5, 0.5]`, `overlay.text` max 200 chars, `dialogue.text` max 500 chars, total shot `duration_sec` in `[5.0, 1200.0]`) to `_BaseLLMAdapter._build_compile_prompt` for both Gemini and Nemotron adapters without altering `CameraMotionIR` bounds.

## [1.2.1] - 2026-12-20

### Fixed
- Raised Gemini `maxOutputTokens` from `8192` to `65536` in both story-formatting and IR-compilation payloads to prevent truncated live `EpisodeIR` responses.
- Embedded `EpisodeIR.model_json_schema()` in the shared compile prompt for both `GeminiLLMAdapter` and `NemotronLLMAdapter` so models emit exact schema-valid keys.
- Detected `finishReason == "MAX_TOKENS"` in `GeminiLLMAdapter._extract_text` and raised a non-retryable `StudioPluginError` reporting `maxOutputTokens` truncation instead of a raw JSON decode error.
- Bumped `STUDIO_VERSION` to `1.2.1` and appended `?v=1.2.1` cache-busting query strings to `/static/studio.css` and `/static/studio.js` in `index.html`.

## [1.2.0] - 2026-12-20

### Added
- Native **AniCraft 0.3.0** CLI render backend (`AniCraftRenderBackend` and `detect_anicraft_cli`) producing editable `.anicraft` project files with 2.5D parallax layer depth and camera zoom keyframes.
- Automatic backend selection via `STORYFORGE_RENDER_BACKEND` (`auto`, `anicraft`, or `ffmpeg`) and optional `ANICRAFT_CLI_PATH` override.
- Editable `.anicraft` sidecar copied beside mastered `<episode>.mp4` output and served via `GET /api/episodes/{episode_id}/anicraft`.
- Web Studio backend badge (`AniCraft` / `FFmpeg`) in the top bar from `GET /api/studio/info` (`render_backend`) and conditional `Download .anicraft` button.
- ArtCraft / AniCraft community positioning in `README.md`.
- Unit tests and conditional real `anicraft-cli` smoke test in `tests/unit/test_anicraft_renderer.py`.

## [1.1.0] - 2026-12-18

### Added
- Flagship darkroom 3-pane Web Studio UI served as pure offline static HTML/CSS/JS (`/static/studio.css`, `/static/studio.js`).
- Collapsible bottom shot storyboard filmstrip displaying shot IDs, durations, backgrounds, camera zoom ranges, and dialogue previews.
- Live script telemetry bar showing line count, word count, and estimated runtime at 145 WPM.
- Saved episode rail with status pills, quick selection, and `+ New` episode flow.
- Additive studio APIs: `GET /api/studio/info`, `GET /api/episodes`, `GET /api/episodes/{episode_id}/storyboard`, and `GET /api/style-packs`.
- Optional `ICheckpointListingStore` protocol and `SQLiteCheckpointCaretaker.list_summaries()` single-query episode summary listing.
- `StudioEngineFacade.list_episodes()` and `StudioEngineFacade.get_storyboard(episode_id)` projections.
- CLI `storyforge studio` now passes `mode="LIVE"` or `mode="OFFLINE"` to the web studio.

## [1.0.1] - 2026-12-17

### Fixed
- JavaScript error wrapper for studio action buttons.
- Video preview cache-busting query string on render reload.
- `.env` loader preserving shell overrides and `ExitStack` HTTP client socket cleanup.
- CLI `--live` option and `episode_id` path traversal guard.
- Removed runtime `assert` statements.
- Frozen `--no-dev` Dockerfile build.

## [1.0.0] - 2026-12-17

### Added
- Initial Apache-2.0 open-source release of StoryForge 2D.
