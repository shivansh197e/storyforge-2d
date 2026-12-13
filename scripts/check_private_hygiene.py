#!/usr/bin/env python3
"""
Check private hygiene - ensures no private files or secrets are tracked in git.
Exits with code 1 if violations found, 0 otherwise.
"""
import re
import subprocess
import sys
from pathlib import Path


def get_tracked_files() -> list[str]:
    try:
        result = subprocess.run(
            ["git", "ls-files"],
            capture_output=True,
            text=True,
            check=True,
        )
        return result.stdout.strip().split("\n")
    except subprocess.CalledProcessError as e:
        print(f"Error running git ls-files: {e}", file=sys.stderr)
        return []


def is_private_path(file_path: str) -> bool:
    private_path_patterns = [
        r"^packs/private/",
        r"^voice_samples/",
        r"^\.env$",
    ]
    return any(re.match(pattern, file_path) for pattern in private_path_patterns)


def has_user_paths(content: str) -> list[str]:
    violations = []
    if re.search(r"C:\\Users\\", content, re.IGNORECASE):
        violations.append("Windows user path found")
    if re.search(r"/Users/[A-Za-z0-9._-]+/", content):
        violations.append("Mac user path found")
    if re.search(r"/home/[A-Za-z0-9._-]+/", content):
        violations.append("Linux user path found")
    return violations


def has_api_keys(content: str) -> list[str]:
    violations = []
    api_key_patterns = [
        r"AIza[A-Za-z0-9_-]{35}",
        r"nvapi-[A-Za-z0-9_-]{30,}",
    ]
    for pattern in api_key_patterns:
        if re.search(pattern, content):
            violations.append("Potential API key leak")
    return violations


def check_file(file_path: str, script_path: Path) -> list[str]:
    if not file_path:
        return []
    if Path(file_path).resolve() == script_path:
        return []

    violations = []

    if is_private_path(file_path):
        violations.append(f"Tracked file in private path: {file_path}")

    try:
        content = Path(file_path).read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return violations

    for msg in has_user_paths(content):
        violations.append(f"{msg} in: {file_path}")

    for msg in has_api_keys(content):
        violations.append(f"{msg} in: {file_path}")

    return violations


def main() -> int:
    tracked_files = get_tracked_files()
    if not tracked_files:
        return 1

    script_path = Path("scripts/check_private_hygiene.py").resolve()
    violations = []

    for file_path in tracked_files:
        violations.extend(check_file(file_path, script_path))

    if violations:
        print("PRIVATE HYGIENE VIOLATIONS FOUND:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1

    print("Private hygiene check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())