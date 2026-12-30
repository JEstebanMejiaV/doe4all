"""Check that the package version is the same everywhere before a release.

The version lives in two places: ``pyproject.toml`` (what PyPI publishes) and
``doe4all/__init__.py`` (what ``doe4all.__version__`` reports). This script fails if
they differ, and, given a git tag such as ``v0.1.0``, if the tag does not match.

Usage::

    python tools/check_version.py            # compare pyproject and __init__
    python tools/check_version.py v0.1.0     # also compare with a release tag
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def pyproject_version() -> str:
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    section = text.split("[tool.poetry]", 1)[1].split("\n[", 1)[0]
    match = re.search(r'^version\s*=\s*"([^"]+)"', section, re.M)
    if not match:
        raise SystemExit("no version found in [tool.poetry] of pyproject.toml")
    return match.group(1)


def package_version() -> str:
    text = (ROOT / "doe4all" / "__init__.py").read_text(encoding="utf-8")
    match = re.search(r'^__version__\s*=\s*"([^"]+)"', text, re.M)
    if not match:
        raise SystemExit("no __version__ found in doe4all/__init__.py")
    return match.group(1)


def check(tag: str | None = None) -> str:
    """Return the version, or raise ``SystemExit`` with a readable message."""
    project, package = pyproject_version(), package_version()
    if project != package:
        raise SystemExit(
            f"version mismatch: pyproject.toml has {project}, "
            f"doe4all/__init__.py has {package}"
        )
    if tag is not None and tag != f"v{project}":
        raise SystemExit(f"tag {tag!r} does not match the package version v{project}")
    return project


if __name__ == "__main__":
    version = check(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"version {version} is consistent")
