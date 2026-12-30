"""Release checks: consistent version and correct packaging metadata."""

import importlib.util
import os
import pathlib
import re

import pytest

import doe4all

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_version", ROOT / "tools" / "check_version.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_versions_agree():
    checker = _checker()
    assert checker.check() == doe4all.__version__
    assert checker.check(f"v{doe4all.__version__}") == doe4all.__version__


def test_wrong_tag_is_rejected():
    checker = _checker()
    with pytest.raises(SystemExit, match="does not match"):
        checker.check("v9.9.9")
    with pytest.raises(SystemExit, match="does not match"):
        checker.check(doe4all.__version__)  # tag without the leading "v"


def test_version_is_pep440():
    assert re.fullmatch(
        r"\d+\.\d+\.\d+((a|b|rc)\d+)?(\.post\d+)?(\.dev\d+)?", doe4all.__version__
    )


@pytest.mark.skipif(
    not os.environ.get("DOE4ALL_EXPECT_INSTALLED"),
    reason="only when testing a built wheel (publish workflow)",
)
def test_tests_run_against_the_installed_wheel():
    assert "site-packages" in pathlib.Path(doe4all.__file__).parts
    assert (pathlib.Path(doe4all.__file__).parent / "py.typed").is_file()


def test_package_ships_type_information():
    assert (ROOT / "doe4all" / "py.typed").is_file()


def test_pypi_metadata_is_complete():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for field in (
        "description",
        "license",
        "readme",
        "homepage",
        "repository",
        "documentation",
        "keywords",
        "classifiers",
    ):
        assert re.search(
            rf"^{field}\s*=", text, re.M
        ), f"missing {field} in pyproject.toml"
    assert "[tool.poetry.urls]" in text
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "pip install doe4all" in readme
    assert "pip install ." not in readme, "PyPI users cannot install from '.'"
