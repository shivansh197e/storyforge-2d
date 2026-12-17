## Summary

Describe the user-visible change and link the relevant issue.

## Changes

-
-

## Verification

All four required gates must pass:

- [ ] `uv run python scripts/check_private_hygiene.py`
- [ ] `uv run ruff check src tests scripts`
- [ ] `uv run mypy src`
- [ ] `uv run pytest` (coverage remains at least 85%)

## Compatibility and safety

- [ ] Architecture boundaries are preserved (`application/` does not import `infrastructure/`).
- [ ] Tests cover changed behavior without requiring hosted APIs.
- [ ] No secrets, personal paths, private packs, or voice samples are included.
- [ ] Configuration, documentation, and migration notes are updated where needed.
