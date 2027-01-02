"""Dependency, workflow and distribution hygiene contracts."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_dependency_hygiene", ROOT / "tools" / "check_dependency_hygiene.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_dependency_and_workflow_contracts_pass():
    checker = _checker()

    assert checker.check() == []


def test_python_310_toml_compatibility_is_declared():
    checker = _checker()
    dependency = checker._load_project()["tool"]["poetry"]["dependencies"]["tomli"]

    assert dependency == {"version": ">=2.0", "python": "<3.11"}
    assert checker.tomllib.loads("value = 1")["value"] == 1


def test_runtime_foundation_and_optional_extras_are_explicit():
    checker = _checker()

    assert checker.CORE_RUNTIME == {"numpy", "pandas", "scipy"}
    assert checker.EXPECTED_EXTRAS["plots"] == {"matplotlib"}
    assert checker.EXPECTED_EXTRAS["docs"] == {
        "mkdocs",
        "mkdocs-material",
        "mkdocstrings",
        "mkdocs-jupyter",
    }


def test_present_distribution_archives_exclude_local_content():
    checker = _checker()
    dist = ROOT / "dist"
    if not dist.is_dir():
        return

    archives = sorted(dist.glob("*.whl")) + sorted(dist.glob("*.tar.gz"))
    assert archives
    for archive in archives:
        assert checker.distribution_issues(archive) == [], archive.name
