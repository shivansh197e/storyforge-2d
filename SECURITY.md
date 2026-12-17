# Security Policy

## Supported version

Security fixes are developed against the current `1.0.0` release line and the main branch.

## Report a vulnerability

Do **not** open a public issue for a suspected vulnerability. Use the repository hosting service's private security-advisory or maintainer-contact facility. Include:

- Affected version and operating system.
- Reproduction steps or a minimal proof of concept.
- Security impact and any suggested mitigation.

Remove API keys, personal paths, private packs, and other sensitive data from reports. Maintainers will triage the report and coordinate a fix and disclosure; no public exploit details should be released before a fix is available.

## Built-in safeguards

- Asset and character-pack loading resolves paths within approved roots and rejects absolute paths, traversal, and missing files.
- Web Studio episode IDs reject path separators and traversal segments before filesystem access.
- `scripts/check_private_hygiene.py` checks tracked files for private paths, personal filesystem paths, and supported API-key patterns.
- `.env`, private packs, voice samples, local checkpoints, and generated media are excluded by repository ignore rules. Docker also excludes secrets and private assets from build context.
- Provider errors use explicit authentication, rate-limit, validation, and rendering categories to avoid silent unsafe fallbacks.

## Local Studio boundary

The default CLI binds the Studio to `127.0.0.1`. It is intended for local use and does not provide multi-user authentication. Docker deliberately binds to `0.0.0.0` for container port forwarding; do not expose that port to an untrusted network.
