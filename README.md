# StoryForge 2D

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)
[![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?logo=githubactions&logoColor=white)](.github/workflows/ci.yml)

Local-first, pure-Python 2D story animation with a human approval gate, offline adapters, FFmpeg rendering, and a local web studio. **v1.0.0** runs a complete demo without API keys.

## 30-second Quickstart

Prerequisites: Python 3.11+, [uv](https://docs.astral.sh/uv/), and FFmpeg on `PATH`.

```bash
uv sync --extra studio
uv run storyforge demo --output-dir ./demo_out
```

Open `demo_out/demo_episode.mp4`, or launch the local Studio:

```bash
uv run storyforge studio
```

Visit **http://127.0.0.1:8000**. With Docker, use `docker compose up` instead; FFmpeg is included in the image.

## What is included

- Draft → human approval → compiled IR → voiced → rendered → mastered workflow.
- Typer/Rich CLI and a local FastAPI Studio with native browser JavaScript.
- Deterministic offline LLM, image, TTS, and lip-sync adapters.
- FFmpeg Ken Burns motion, animated pose overlays, and loudness normalization.
- SQLite checkpoints and explicit failure states.
- Optional hosted Gemini/NVIDIA providers for live integrations.

## Architecture

```text
presentation → application → domain ← infrastructure
```

| Layer | Responsibility |
|---|---|
| `presentation/` | CLI, Web Studio, and composition-root wiring |
| `application/` | Pipelines, state machine, validation, and render orchestration |
| `domain/` | Protocols, immutable IR, timeline, and errors |
| `infrastructure/` | FFmpeg, HTTP, Pillow, SQLite, and provider adapters |

The codebase uses State, Adapter/Strategy, Facade, Proxy, Builder, Flyweight, and Memento patterns. Performance structures include content-addressed render/LLM caches, an LRU asset pool, bounded zero-copy frame streaming, concurrent TTS/scene rendering, and NumPy-vectorized image processing.

## Documentation

- **[Installation and User Guide](docs/USER_GUIDE.md)** — setup, configuration, CLI, Studio, character packs, and troubleshooting.
- **[Contributing](CONTRIBUTING.md)** — architecture rules, adapter development, and required quality gates.
- **[Security](SECURITY.md)** — reporting process and built-in safeguards.

### Verify a checkout

```bash
uv sync --extra dev --extra studio
uv run python scripts/check_private_hygiene.py
uv run ruff check src tests scripts
uv run mypy src
uv run pytest
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
