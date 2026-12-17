# Contributing to StoryForge 2D

Keep changes small, tested, and inside the architecture boundaries. Never commit private packs, voice samples, `.env`, credentials, or personal paths.

## Workflow

1. Fork the repository and create a focused branch: `git switch -c feat/short-description`.
2. Install development and Studio dependencies:

   ```bash
   uv sync --extra dev --extra studio
   ```

3. Make the change and add or update tests for changed behavior.
4. Run all quality gates locally.
5. Commit only intended files, push your branch, and open a pull request with the completed PR checklist.

## Required quality gates

All four must exit successfully:

```bash
uv run python scripts/check_private_hygiene.py
uv run ruff check src tests scripts
uv run mypy src
uv run pytest
```

Requirements include Python 3.11+, strict mypy, Ruff McCabe complexity `C901 <= 10`, and test coverage of at least 85%. Do not use runtime assertions for control flow.

## Architecture rules

```text
presentation → application → domain ← infrastructure
```

- `domain/`: protocols, IR, errors, and timeline logic; no provider SDKs, FFmpeg, or infrastructure imports.
- `application/`: use cases and orchestration; never import `infrastructure/`.
- `infrastructure/`: concrete adapters and external I/O.
- `presentation/`: CLI, Web Studio, and composition-root dependency wiring.

Preserve existing interfaces and error types. Keep public packs generic; do not read or add files under `packs/private/` or `voice_samples/`.

## Add a plugin adapter

1. Choose the protocol in `storyforge.domain.protocols`: `ILLMProvider`, `ITTSProvider`, `IImageGenStrategy`, `ILipSyncEngine`, or `IRenderBackend`.
2. Implement that protocol in the appropriate `infrastructure/` module without changing domain dependencies.
3. Validate inputs at trust boundaries and use `StudioPluginError` subclasses with a stable provider name and retry semantics.
4. Add deterministic unit tests with fake runners/transports or real temporary files; do not require hosted APIs in CI.
5. Wire concrete implementations only in the presentation composition root, preserving offline alternatives.

See `llm_adapters.py`, `voice_adapters.py`, `image_adapters.py`, `lipsync_adapters.py`, and `ffmpeg_renderer.py` for existing patterns.

## Pull requests

Use [.github/PULL_REQUEST_TEMPLATE.md](.github/PULL_REQUEST_TEMPLATE.md). Explain user-visible behavior, link the relevant issue, and document any configuration or migration impact. By contributing, you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).
