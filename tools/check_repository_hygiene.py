"""Fail if local tooling or generated artifacts are tracked by Git."""

from __future__ import annotations

import fnmatch
import subprocess
import sys
from pathlib import Path, PurePosixPath

_REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
_IGNORED_LOCAL_PATHS = (
    ".kiro/",
    ".kiro/steering/example.md",
    ".kiro/skills/example/SKILL.md",
    ".kiro/specs/example/requirements.md",
)
_IGNORED_GENERATED_PATHS = (
    ".cache/example",
    ".coverage",
    ".env.local",
    ".hypothesis/constants/example",
    ".ipynb_checkpoints/example.ipynb",
    "build/example",
    "dist/example.whl",
    "docs/_build/example.html",
    "example.tar.gz",
    "example.tmp",
    "example.whl",
    "site/example.html",
)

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
    output = subprocess.check_output(["git", "ls-files", "-z"], cwd=_REPOSITORY_ROOT)
    return [name for name in output.decode("utf-8").split("\0") if name]


def _local_tooling_issues() -> list[str]:
    """Return violations of the local-only Kiro boundary."""

    issues: list[str] = []
    for name in (*_IGNORED_LOCAL_PATHS, *_IGNORED_GENERATED_PATHS):
        result = subprocess.run(
            ["git", "check-ignore", "--no-index", "--quiet", "--", name],
            cwd=_REPOSITORY_ROOT,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if result.returncode != 0:
            issues.append(f"{name} is not ignored by Git")

    configuration_paths = [
        _REPOSITORY_ROOT / "pyproject.toml",
        _REPOSITORY_ROOT / "mkdocs.yml",
        *_REPOSITORY_ROOT.joinpath(".github", "workflows").glob("*.y*ml"),
    ]
    for path in configuration_paths:
        if path.is_file() and ".kiro" in path.read_text(encoding="utf-8").lower():
            relative_path = path.relative_to(_REPOSITORY_ROOT).as_posix()
            issues.append(f"{relative_path} depends on local .kiro content")
    return issues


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
    local_tooling_issues = _local_tooling_issues()
    if offenders or local_tooling_issues:
        print("Repository hygiene check failed:")
        if offenders:
            print("These local files are tracked:")
            for name, reason in offenders:
                print(f"- {name} ({reason})")
        if local_tooling_issues:
            print("The local-tooling and generated-artifact boundary is not preserved:")
            for issue in local_tooling_issues:
                print(f"- {issue}")
        return 1
    print("Repository hygiene check passed: no local artifacts are tracked.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
