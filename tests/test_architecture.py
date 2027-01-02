"""Deterministic contracts for package architecture and calculation ownership."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_architecture", ROOT / "tools" / "check_architecture.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_current_package_has_no_cycles_or_boundary_violations():
    checker = _checker()

    graph = checker.build_import_graph()

    assert checker.check_architecture() == ()
    assert checker.unexpected_dependency_cycles(graph) == ()
    assert checker.find_dependency_cycles(graph) == (
        ("doe4all.personal.analysis", "doe4all.personal.plans"),
    )


def test_shared_helpers_and_compatibility_paths_have_one_way_edges():
    checker = _checker()
    graph = checker.build_import_graph()

    assert checker.find_boundary_violations(graph) == ()
    assert graph["doe4all.cases"] == {"doe4all.data"}
    assert graph["doe4all.reporting"] == {"doe4all.report"}
    assert checker.find_compatibility_violations(graph=graph) == ()


def test_new_cycle_is_reported_deterministically():
    checker = _checker()

    graph = {"doe4all.a": {"doe4all.b"}, "doe4all.b": {"doe4all.a"}}

    assert checker.find_dependency_cycles(graph) == (("doe4all.a", "doe4all.b"),)


def test_new_duplicate_definition_is_reported_deterministically():
    checker = _checker()

    duplicates = checker.duplicate_definitions(
        {"canonical": {"doe4all.analysis"}, "new_formula": {"doe4all.a", "doe4all.b"}}
    )

    assert duplicates == (
        checker.DuplicateDefinition("new_formula", ("doe4all.a", "doe4all.b")),
    )


def test_existing_duplicate_baseline_is_closed():
    checker = _checker()

    assert checker.find_duplicate_calculation_paths() == ()


def test_architecture_checker_runs_as_a_clean_checkout_tool():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_architecture.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "no new cycles" in result.stdout
