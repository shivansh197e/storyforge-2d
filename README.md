# StoryForge 2D

A 2D story generation and rendering engine.

## Installation

```bash
uv sync --extra dev
```

## Development

```bash
# Run quality gates
uv run python scripts/check_private_hygiene.py
uv run ruff check src tests scripts
uv run mypy src
uv run pytest
```