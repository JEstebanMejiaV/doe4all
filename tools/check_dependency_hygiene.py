"""Check dependency boundaries, package metadata, workflows, and distributions.

This checker uses only the Python standard library so it can run before optional
plotting and documentation dependencies are installed.  It complements Poetry's
lock validation; it does not resolve dependencies or contact a package index.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
import tarfile
import zipfile

try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - exercised on Python 3.10
    import tomli as tomllib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

CORE_RUNTIME = frozenset({"numpy", "pandas", "scipy"})
PYTHON_COMPATIBILITY = frozenset({"tomli"})
OPTIONAL_RUNTIME = frozenset(
    {"matplotlib", "mkdocs", "mkdocs-material", "mkdocstrings", "mkdocs-jupyter"}
)
EXPECTED_EXTRAS = {
    "plots": frozenset({"matplotlib"}),
    "docs": frozenset({"mkdocs", "mkdocs-material", "mkdocstrings", "mkdocs-jupyter"}),
}
SUPPORTED_PYTHON = ("3.10", "3.11", "3.12", "3.13", "3.14", "3.15")
WORKFLOW_FILES = (
    ".github/workflows/ci.yml",
    ".github/workflows/ci-full.yml",
    ".github/workflows/docs.yml",
    ".github/workflows/publish.yml",
)


def _load_project() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


def _dependency_spec_uses_external_source(value: Any) -> bool:
    if isinstance(value, dict):
        if {"git", "url", "path"}.intersection(value):
            return True
        return any(
            _dependency_spec_uses_external_source(item) for item in value.values()
        )
    if isinstance(value, list):
        return any(_dependency_spec_uses_external_source(item) for item in value)
    return False


def _project_issues() -> list[str]:
    project = _load_project()["tool"]["poetry"]
    dependencies = project["dependencies"]
    issues: list[str] = []

    if dependencies.get("python") != "^3.10":
        issues.append("[tool.poetry.dependencies] python must remain ^3.10")

    runtime_names = set(dependencies) - {"python"} - PYTHON_COMPATIBILITY
    expected_names = CORE_RUNTIME | OPTIONAL_RUNTIME
    if runtime_names != expected_names:
        issues.append(
            "runtime dependencies must be exactly the core foundation plus optional "
            f"features; unexpected or missing names: {sorted(runtime_names ^ expected_names)}"
        )
    for name in CORE_RUNTIME:
        spec = dependencies.get(name)
        if isinstance(spec, dict) and spec.get("optional"):
            issues.append(f"core runtime dependency {name} cannot be optional")
    for name in OPTIONAL_RUNTIME:
        spec = dependencies.get(name)
        if not isinstance(spec, dict) or not spec.get("optional"):
            issues.append(f"optional dependency {name} must be marked optional")
    for name in PYTHON_COMPATIBILITY:
        spec = dependencies.get(name)
        if not isinstance(spec, dict) or spec.get("python") != "<3.11":
            issues.append(
                f"compatibility dependency {name} must be limited to Python <3.11"
            )
    actual_extras = {
        name: frozenset(values) for name, values in project.get("extras", {}).items()
    }
    if actual_extras != EXPECTED_EXTRAS:
        issues.append("extras must isolate plotting and documentation dependencies")
    for name, spec in dependencies.items():
        if _dependency_spec_uses_external_source(spec):
            issues.append(
                f"dependency {name} uses an unreviewed path, URL or Git source"
            )

    classifiers = set(project.get("classifiers", []))
    required_classifiers = {
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        *(
            f"Programming Language :: Python :: {version}"
            for version in SUPPORTED_PYTHON
        ),
    }
    missing = sorted(required_classifiers - classifiers)
    if missing:
        issues.append(f"pyproject.toml is missing classifiers: {missing}")
    if project.get("license") != "MIT":
        issues.append("pyproject.toml must declare the MIT license")
    if not (ROOT / "LICENSE").is_file():
        issues.append("LICENSE is required by the package metadata")

    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    if not re.search(r"^license:\s*MIT\s*$", citation, re.MULTILINE):
        issues.append("CITATION.cff must declare license: MIT")
    return issues


def _lock_issues() -> list[str]:
    lock_path = ROOT / "poetry.lock"
    if not lock_path.is_file():
        return ["poetry.lock is required for reproducible dependency installation"]
    lock = tomllib.loads(lock_path.read_text(encoding="utf-8"))
    metadata = lock.get("metadata", {})
    issues: list[str] = []
    project = _load_project()["tool"]["poetry"]
    if not metadata.get("content-hash"):
        issues.append("poetry.lock metadata must contain a content-hash")
    if metadata.get("python-versions") != project["dependencies"]["python"]:
        issues.append("poetry.lock Python range does not match pyproject.toml")
    package_names = {package["name"] for package in lock.get("package", [])}
    for name in set(project["dependencies"]) - {"python"}:
        if name not in package_names:
            issues.append(f"poetry.lock has no entry for declared dependency {name}")
    return issues


def _workflow_issues() -> list[str]:
    issues: list[str] = []
    for relative in WORKFLOW_FILES:
        path = ROOT / relative
        if not path.is_file():
            issues.append(f"missing workflow {relative}")
            continue
        text = path.read_text(encoding="utf-8")
        if "secrets." in text:
            issues.append(f"{relative} must not reference repository secrets")
        if "actions/checkout@" in text:
            if text.count("actions/checkout@") != text.count(
                "persist-credentials: false"
            ):
                issues.append(
                    f"{relative} must disable checkout credential persistence"
                )
        if "permissions:" not in text:
            issues.append(f"{relative} must declare least-privilege permissions")
        if relative in {
            ".github/workflows/ci.yml",
            ".github/workflows/ci-full.yml",
            ".github/workflows/docs.yml",
        }:
            if "contents: read" not in text:
                issues.append(f"{relative} must grant contents: read explicitly")
            if "python tools/check_repository_hygiene.py" not in text:
                issues.append(f"{relative} must run the repository hygiene check")
    ci_path = ROOT / ".github/workflows/ci.yml"
    for relative in (".github/workflows/ci.yml", ".github/workflows/ci-full.yml"):
        text = (ROOT / relative).read_text(encoding="utf-8")
        for version in SUPPORTED_PYTHON:
            if f'"{version}"' not in text:
                issues.append(f"{relative} must test supported Python {version}")
        for command in (
            "python tools/check_repository_hygiene.py",
            "python tools/check_release_state.py",
            "python -m pytest",
        ):
            if command not in text:
                issues.append(f"{relative} must run {command}")
    ci_text = ci_path.read_text(encoding="utf-8")
    for command in (
        "black --check doe4all tests tools/*.py",
        "isort --check --profile black doe4all tests tools/*.py",
        "mypy",
        "mkdocs build --strict",
        "check_installed_package.py",
    ):
        if command not in ci_text:
            issues.append(f".github/workflows/ci.yml must run {command}")
    docs = (ROOT / ".github/workflows/docs.yml").read_text(encoding="utf-8")
    if "inputs.deploy == true" not in docs:
        issues.append("docs deployment must require explicit workflow approval")
    publish = (ROOT / ".github/workflows/publish.yml").read_text(encoding="utf-8")
    for command in (
        "python tools/check_release_state.py",
        "python -m build",
        "python -m twine check --strict",
        "check_installed_package.py",
    ):
        if command not in publish:
            issues.append(f"publish workflow must run {command}")
    if "approve_testpypi == true" not in publish:
        issues.append("TestPyPI publishing must require explicit workflow approval")
    if "name: pypi" not in publish:
        issues.append("PyPI publishing must use the protected pypi environment")
    if "id-token: write" not in publish:
        issues.append(
            "publish workflow must use an OIDC id-token for trusted publishing"
        )
    if re.search(r"(?i)password\s*[:=]", publish):
        issues.append("publish workflow must not use password-based publishing")
    if "contents: read" not in publish:
        issues.append("publish build must grant contents: read explicitly")
    return issues


def _plot_import_issues() -> list[str]:
    path = ROOT / "doe4all" / "plots.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    top_level_imports: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_level_imports.extend(
                alias.name.split(".", 1)[0] for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom) and node.module:
            top_level_imports.append(node.module.split(".", 1)[0])
    if "matplotlib" in top_level_imports:
        return ["doe4all.plots must import matplotlib lazily so plots remain optional"]
    return []


def _archive_names(path: Path) -> list[str]:
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            return archive.namelist()
    if path.name.endswith(".tar.gz"):
        with tarfile.open(path, mode="r:gz") as archive:
            return archive.getnames()
    raise ValueError(f"unsupported distribution archive: {path}")


def distribution_issues(path: Path) -> list[str]:
    """Return package-content violations for one wheel or source archive."""

    try:
        names = _archive_names(path)
    except (OSError, tarfile.TarError, zipfile.BadZipFile) as exc:
        return [f"{path.name} cannot be read: {exc}"]
    normalized = [name.replace("\\", "/").lstrip("./") for name in names]
    lower = [name.lower() for name in normalized]
    issues: list[str] = []
    forbidden_segments = {
        ".kiro",
        ".github",
        ".cache",
        "tests",
        "docs",
        "tools",
        "site",
        "dist",
        "build",
        "__pycache__",
    }
    leaked = [
        name
        for name in normalized
        if any(segment in forbidden_segments for segment in Path(name).parts)
        or name.lower().endswith(".pyc")
    ]
    if leaked:
        issues.append(f"{path.name} contains local or generated files: {leaked[:5]}")
    if not any(name.endswith("doe4all/__init__.py") for name in normalized):
        issues.append(f"{path.name} does not contain the doe4all package")
    if not any(name.endswith("doe4all/py.typed") for name in normalized):
        issues.append(f"{path.name} does not contain doe4all/py.typed")
    if not any(name.endswith("LICENSE") for name in normalized):
        issues.append(f"{path.name} does not contain the MIT license file")
    if any(name.startswith(".") for name in lower):
        issues.append(f"{path.name} contains a hidden top-level path")
    return issues


def check() -> list[str]:
    """Return deterministic dependency and security hygiene violations."""

    return (
        _project_issues() + _lock_issues() + _workflow_issues() + _plot_import_issues()
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dist",
        type=Path,
        help="also inspect wheel and source archives in this directory",
    )
    args = parser.parse_args()
    issues = check()
    if args.dist:
        for path in sorted(args.dist.glob("*.whl")) + sorted(
            args.dist.glob("*.tar.gz")
        ):
            issues.extend(distribution_issues(path))
    if issues:
        print("Dependency and security hygiene check failed:")
        for issue in issues:
            print(f"- {issue}")
        return 1
    print("Dependency and security hygiene check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
