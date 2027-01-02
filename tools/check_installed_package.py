"""Validate that an installed distribution imports outside the source checkout.

The check is intentionally small and dependency-free so CI and the release workflow
can run it from a temporary directory after installing a source distribution or wheel.
"""

from __future__ import annotations

import importlib
import sys
import sysconfig
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _is_relative_to(path: Path, parent: Path) -> bool:
    """Return whether *path* is inside *parent* on the current platform."""

    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True


def check() -> Path:
    """Import the installed package and return its location.

    The source checkout must not satisfy this check.  This prevents a package
    validation job from accidentally importing ``doe4all/`` from the repository
    instead of the distribution that is about to be published.
    """

    package = importlib.import_module("doe4all")
    package_file = Path(package.__file__ or "").resolve()
    if not package_file.is_file():
        raise SystemExit("installed doe4all package has no importable __file__")
    if _is_relative_to(package_file, ROOT):
        raise SystemExit(
            "doe4all imported from the source checkout; run this check from a "
            "temporary directory after installing the distribution"
        )

    purelib = Path(sysconfig.get_paths()["purelib"]).resolve()
    if not _is_relative_to(package_file, purelib):
        raise SystemExit(
            f"doe4all imported from {package_file}, outside the installed environment"
        )

    importlib.import_module("doe4all.data")
    importlib.import_module("doe4all.report")
    if not package_file.parent.joinpath("py.typed").is_file():
        raise SystemExit("installed doe4all package is missing py.typed")
    return package_file


def main() -> int:
    path = check()
    print(f"installed doe4all imports from {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
