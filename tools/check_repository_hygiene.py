"""Fail if local tooling or generated artifacts are tracked by Git."""

from __future__ import annotations

import fnmatch
import subprocess
import sys
from pathlib import PurePosixPath

_FORBIDDEN_DIRECTORIES = {
    ".ai",
    ".amazonq",
    ".augment",
    ".cache",
    ".claude",
    ".cline",
    ".codex",
    ".continue",
    ".copilot",
    ".cursor",
    ".firebender",
    ".fleet",
    ".gemini",
    ".history",
    ".hypothesis",
    ".idea",
    ".ipynb_checkpoints",
    ".jupyter",
    ".junie",
    ".kiro",
    ".kilocode",
    ".mypy_cache",
    ".nox",
    ".pytest_cache",
    ".pyright",
    ".pytype",
    ".qodo",
    ".roo",
    ".ruff_cache",
    ".tabnine",
    ".tox",
    ".trae",
    ".vscode",
    ".windsurf",
    ".zed",
    "__pycache__",
    "build",
    "dist",
    "htmlcov",
    "site",
    ".venv",
    "env",
    "venv",
}
_FORBIDDEN_BASENAMES = {
    ".coverage",
    ".coverage.",
    ".DS_Store",
    ".dmypy.json",
    ".python_history",
    "Desktop.ini",
    "Thumbs.db",
    "celerybeat-schedule",
    "celerybeat.pid",
}
_FORBIDDEN_SUFFIXES = (
    "*.bak",
    "*.code-workspace",
    "*.log",
    "*.nbconvert.ipynb",
    "*.orig",
    "*.pyc",
    "*.pyo",
    "*.rej",
    "*.swo",
    "*.swp",
    "*.temp",
    "*.tmp",
    "*~",
)


def _tracked_files() -> list[str]:
    output = subprocess.check_output(["git", "ls-files", "-z"])
    return [name for name in output.decode("utf-8").split("\0") if name]


def _reason(name: str) -> str | None:
    path = PurePosixPath(name.replace("\\", "/"))
    if any(
        part in _FORBIDDEN_DIRECTORIES or part.endswith(".egg-info")
        for part in path.parts
    ):
        return "local or generated directory"
    if path.name in _FORBIDDEN_BASENAMES or path.name.startswith(".coverage."):
        return "local test or operating-system file"
    if path.name == ".env" or (
        path.name.startswith(".env.") and path.name != ".env.example"
    ):
        return "local secret file"
    if any(fnmatch.fnmatch(path.name, pattern) for pattern in _FORBIDDEN_SUFFIXES):
        return "temporary or editor backup file"
    return None


def main() -> int:
    offenders = [(name, _reason(name)) for name in _tracked_files()]
    offenders = [(name, reason) for name, reason in offenders if reason]
    if offenders:
        print("Repository hygiene check failed. These local files are tracked:")
        for name, reason in offenders:
            print(f"- {name} ({reason})")
        return 1
    print("Repository hygiene check passed: no local artifacts are tracked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
