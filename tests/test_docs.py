"""Run Python code blocks in the selected documentation pages.

Blocks on one page share a namespace and run in order, like cells in a notebook.
Use a ```text fence for code that must not run. Root guides and the README are covered.
"""

import importlib
import pathlib
import re

import matplotlib
import pytest

matplotlib.use("Agg")

DOCS = pathlib.Path(__file__).resolve().parent.parent / "docs"
ROOT = DOCS.parent
REDIRECT_MARKER = re.compile(r"^<!-- doe4all-redirect: (\S+) -->$")
# Pages that legitimately carry no runnable Python block.
NO_PYTHON_BLOCK_PAGES = frozenset({"development.md", "limitations.md"})


def _is_redirect_stub(path: pathlib.Path) -> bool:
    """Return True when the first line is a ``doe4all-redirect`` marker."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return bool(lines) and REDIRECT_MARKER.match(lines[0].strip()) is not None


ROOT_PAGES = sorted(p for p in DOCS.glob("*.md") if not _is_redirect_stub(p))
PAGES = ROOT_PAGES + [ROOT / "README.md"]
FENCE = re.compile(r"^```python[^\n]*\n(.*?)^```", re.S | re.M)
API_DIRECTIVE = re.compile(r"^\s*:::\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*$", re.M)


def _blocks(path: pathlib.Path):
    return FENCE.findall(path.read_text(encoding="utf-8"))


def _resolve_api_target(target: str):
    """Import a module target or resolve a public attribute from its package."""
    parts = target.split(".")
    for module_end in range(len(parts), 0, -1):
        module_name = ".".join(parts[:module_end])
        try:
            obj = importlib.import_module(module_name)
        except ModuleNotFoundError as exc:
            # A missing target module is expected while trying shorter prefixes.
            # Do not hide a missing dependency raised from an existing module.
            if exc.name != module_name:
                raise
            continue
        for attribute in parts[module_end:]:
            obj = getattr(obj, attribute)
        return obj
    raise ModuleNotFoundError(f"cannot import API target {target!r}")


def test_docs_exist():
    assert DOCS.is_dir() and PAGES
    names = {p.name for p in PAGES}
    assert {"index.md", "design.md", "analysis.md", "power.md", "advanced.md"} <= names


def test_readme_routes_users_and_states_support_boundary():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    required_routes = (
        "docs/personal.md",
        "docs/professional.md",
        "docs/advanced.md",
        "docs/limitations.md",
        "docs/api/index.md",
        "docs/engineering/repository-map.md",
    )
    assert all(route in readme for route in required_routes)
    flat = " ".join(readme.split())
    assert re.search(r"The current release line is `\d+\.\d+\.\d+`\.", flat)
    # v0.11.0 released the sequential and Bayesian modules as exploratory.
    assert "sequential and Bayesian functionality is part of the released line" in flat
    assert "unreleased preview" not in flat
    assert "development branch" not in readme.lower()


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_python_blocks_run(page, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)  # pages may write files such as images
    namespace = {"__name__": "__docs__"}
    for i, code in enumerate(_blocks(page), start=1):
        try:
            exec(compile(code, f"{page.name}[block {i}]", "exec"), namespace)
        except Exception as exc:  # noqa: BLE001 - report which block failed
            pytest.fail(f"{page.name}, block {i} failed: {exc!r}\n\n{code}")
    capsys.readouterr()


def test_every_guide_page_has_runnable_examples():
    for page in PAGES:
        if page.name in NO_PYTHON_BLOCK_PAGES:
            continue
        assert _blocks(page), (
            f"{page.name} has no python examples. Add a runnable ```python block, "
            "or, if the page only redirects, make its first line the marker "
            "'<!-- doe4all-redirect: <target> -->' so this test ignores it."
        )


def test_api_directives_reference_real_modules():
    directives = 0
    for page in sorted(DOCS.rglob("*.md")):
        text = page.read_text(encoding="utf-8")
        for match in API_DIRECTIVE.finditer(text):
            directives += 1
            target = match.group(1)
            try:
                _resolve_api_target(target)
            except (ImportError, AttributeError) as exc:
                line = text.count("\n", 0, match.start()) + 1
                pytest.fail(
                    f"{page}:{line}: API directive {target!r} does not resolve: {exc}"
                )
    assert directives, "documentation should contain at least one API directive"
