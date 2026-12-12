# StoryForge 2D — L4 Engineering & Architecture Rules

## 1. Architecture (Strict 4-Layer Unidirectional + Microkernel)
- Layers: `presentation -> application -> domain <- infrastructure`.
- `src/storyforge/domain/` MUST NEVER import FastAPI, FFmpeg, OpenCV, Gemini/AI SDKs, or OS-specific paths.
- Apply SOLID (SRP, OCP, LSP, ISP, DIP) and Law of Demeter; avoid all 9 anti-patterns (no God Objects, no Hard Coding, no Gold Plating, no Telescoping Constructors).

## 2. Private Style & Secret Isolation (ZERO LEAK)
- NEVER create, read, or commit anything inside `packs/private/`, `voice_samples/`, or real secrets in `.env`.
- Public repo ships ONLY generic default packs (`pebble-chibi`, `editorial-pop`, `notepaper-sketch`).

## 3. Mandatory Quality Gates (Every Slice Must Exit 0)
- `uv run python scripts/check_private_hygiene.py`
- `uv run ruff check src tests scripts` (McCabe complexity C901 <= 10)
- `uv run mypy src` (strict mode)
- `uv run pytest` (coverage >= 85%)

## 4. Dual-Agent Workflow
- `plan` (Gemini): Architect, Planner & Strict Code Reviewer only. NEVER edit project files; audit diffs and test outputs against these rules.
- `build` (Kilo Code Nemotron 3 Ultra 550B): Sole Implementer & Tester. Write clean typed code, run all quality gates, and fix errors until every gate exits 0.