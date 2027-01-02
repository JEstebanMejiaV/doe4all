"""Check the public current-release, previous-release and support claims."""

from __future__ import annotations

import pathlib
import re
import sys

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib

ROOT = pathlib.Path(__file__).resolve().parents[1]
EXPECTED_CURRENT = "0.11.1"
EXPECTED_PREVIOUS = "0.11.0"
EXPECTED_SUPPORTED_SERIES = "0.11.x"


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8")


def _require(text: str, fragment: str, path: pathlib.Path) -> None:
    if fragment not in text:
        raise SystemExit(f"{path.relative_to(ROOT)} is missing claim: {fragment}")


def _package_metadata_version() -> str:
    metadata = tomllib.loads(_read(ROOT / "pyproject.toml"))
    try:
        return metadata["tool"]["poetry"]["version"]
    except KeyError as exc:
        raise SystemExit("no version found in [tool.poetry] of pyproject.toml") from exc


def _package_version() -> str:
    match = re.search(
        r'^__version__\s*=\s*"([^"]+)"', _read(ROOT / "doe4all" / "__init__.py"), re.M
    )
    if not match:
        raise SystemExit("no __version__ found in doe4all/__init__.py")
    return match.group(1)


def _citation_version() -> str:
    match = re.search(r'^version:\s*"([^"]+)"', _read(ROOT / "CITATION.cff"), re.M)
    if not match:
        raise SystemExit("no version found in CITATION.cff")
    return match.group(1)


def _release_state_versions(text: str) -> tuple[str, str]:
    match = re.search(
        r"<!--\s*release-state:\s*current=([^\s]+)\s+previous=([^\s]+)\s*-->",
        text,
    )
    if not match:
        raise SystemExit(
            "docs/engineering/release-state.md has no release-state marker"
        )
    return match.group(1), match.group(2)


def check() -> dict[str, str]:
    """Validate the current release, previous release and support claims."""
    state_path = ROOT / "docs" / "engineering" / "release-state.md"
    state_text = _read(state_path)
    current, previous = _release_state_versions(state_text)
    if (current, previous) != (EXPECTED_CURRENT, EXPECTED_PREVIOUS):
        raise SystemExit(
            "release-state marker must declare "
            f"current={EXPECTED_CURRENT} and previous={EXPECTED_PREVIOUS}"
        )

    versions = {
        "pyproject.toml": _package_metadata_version(),
        "doe4all.__version__": _package_version(),
        "CITATION.cff": _citation_version(),
    }
    for source, version in versions.items():
        if version != current:
            raise SystemExit(
                f"{source} declares {version}, but the current release is {current}"
            )

    citation = _read(ROOT / "CITATION.cff")
    if not re.search(r'^date-released:\s*"\d{4}-\d{2}-\d{2}"', citation, re.M):
        raise SystemExit("CITATION.cff must declare date-released")

    readme_path = ROOT / "README.md"
    readme = _read(readme_path)
    _require(readme, f"The current release line is `{current}`.", readme_path)
    _require(
        readme,
        "sequential and Bayesian functionality is part of the released",
        readme_path,
    )
    if "unreleased preview" in readme:
        raise SystemExit("README.md must not describe sequential work as a preview")

    _require(
        state_text,
        f"`{current}` is the current declared release line.",
        state_path,
    )
    _require(state_text, f"`{previous}` is the previous release.", state_path)
    _require(
        state_text,
        f"Security fixes apply to the current released `{EXPECTED_SUPPORTED_SERIES}` line.",
        state_path,
    )
    if "unreleased preview" in state_text:
        raise SystemExit(
            f"{state_path.relative_to(ROOT)} must not describe sequential work "
            "as a preview"
        )

    security_path = ROOT / "SECURITY.md"
    security = _read(security_path)
    _require(security, f"| {EXPECTED_SUPPORTED_SERIES} | Yes |", security_path)
    _require(security, "| Older release lines | No |", security_path)
    if "preview" in security:
        raise SystemExit("SECURITY.md must not describe a preview line")

    changelog_path = ROOT / "CHANGELOG.md"
    changelog = _read(changelog_path)
    _require(changelog, "## [Unreleased]", changelog_path)
    if not re.search(
        rf"^## \[{re.escape(current)}\] - \d{{4}}-\d{{2}}-\d{{2}}$", changelog, re.M
    ):
        raise SystemExit(
            f"{changelog_path.relative_to(ROOT)} must have a dated [{current}] section"
        )
    links = (
        (
            rf"^\[Unreleased\]: .*compare/v{re.escape(current)}\.\.\.HEAD$",
            f"compare unreleased work with v{current}",
        ),
        (
            rf"^\[{re.escape(current)}\]: .*compare/"
            rf"v{re.escape(previous)}\.\.\.v{re.escape(current)}$",
            f"compare v{previous} with v{current}",
        ),
    )
    for pattern, message in links:
        if not re.search(pattern, changelog, re.M):
            raise SystemExit(f"{changelog_path.relative_to(ROOT)} must {message}")

    return {"current": current, "previous": previous}


if __name__ == "__main__":
    state = check()
    print(
        "release state is consistent: "
        f"current {state['current']}, previous {state['previous']}"
    )
    sys.exit(0)
