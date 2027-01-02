"""Repository hygiene contracts for local tooling and generated artifacts."""

import importlib.util
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_repository_hygiene", ROOT / "tools" / "check_repository_hygiene.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_kiro_resources_are_ignored_and_untracked():
    checker = _checker()

    assert checker._local_tooling_issues() == []
    assert not any(
        path == ".kiro" or path.startswith(".kiro/")
        for path in checker._tracked_files()
    )


def test_kiro_probe_matches_directory_ignore_pattern():
    checker = _checker()

    assert checker._IGNORED_LOCAL_PATHS[0] == ".kiro/"


def test_generated_artifacts_are_ignored():
    checker = _checker()

    assert checker._local_tooling_issues() == []


def test_repository_hygiene_check_is_executable():
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "check_repository_hygiene.py")],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert "no local artifacts are tracked" in result.stdout
