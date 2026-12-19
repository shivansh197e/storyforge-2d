# Changelog

All notable changes to StoryForge 2D are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
